from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypedDict

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from numpy.typing import NDArray

from .engine import Action, CatrapEngine, CellType, GridState
from .generator import LevelGenerator

if TYPE_CHECKING:
    from .deadlock import DeadlockAnalyzer
    from .renderer import PygameRenderer

RenderMode = Literal["human", "rgb_array"]


class StepInfo(TypedDict):
    remaining_enemies: int
    is_deadlock: bool
    block_moves: int
    subgoal_completed: bool
    avoid_cell_violated: bool
    reward_true: float


@dataclass(frozen=True)
class RewardConfig:
    step_penalty: float = -0.01
    noop_penalty: float = -0.02
    enemy_defeated: float = 1.5
    subgoal_completed: float = 0.75
    avoid_cell_penalty: float = -1.0
    deadlock_penalty: float = -5.0
    fail_penalty: float = -5.0
    win_bonus: float = 10.0
    shaping_scale: float = 0.05
    gamma: float = 0.99


class CatrapEnv(gym.Env[dict[str, NDArray[np.float32]], np.int64]):
    """Goal-conditioned Gymnasium environment for simplified Catrap."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        generator: LevelGenerator | None = None,
        fixed_levels: list[GridState] | None = None,
        deadlock_analyzer: DeadlockAnalyzer | None = None,
        reward_config: RewardConfig | None = None,
        grid_shape: tuple[int, int] = (10, 13),
        num_channels: int = 8,
        subgoal_dim: int = 10,
        max_steps: int = 200,
        render_mode: RenderMode | None = None,
    ) -> None:
        super().__init__()
        if generator is None and not fixed_levels:
            raise ValueError("Provide at least one of `generator` or `fixed_levels`.")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode: {render_mode}")

        self.generator = generator
        self.fixed_levels = fixed_levels
        self.deadlock_analyzer = deadlock_analyzer
        self.reward_cfg = reward_config or RewardConfig()
        self.height, self.width = grid_shape
        self.num_channels = num_channels
        self.subgoal_dim = subgoal_dim
        self.max_steps = max_steps
        self.render_mode: RenderMode | None = render_mode

        self.observation_space = spaces.Dict(
            {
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
            }
        )
        self.action_space = spaces.Discrete(len(Action))

        self.engine: CatrapEngine | None = None
        self.current_step: int = 0
        self._active_subgoal = np.zeros((self.subgoal_dim,), dtype=np.float32)
        self._target_mask = np.zeros((self.height, self.width), dtype=np.float32)
        self._target_pos: tuple[int, int] | None = None
        self._target_block_id: str | None = None
        self._renderer: PygameRenderer | None = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, int] | None = None,
    ) -> tuple[dict[str, NDArray[np.float32]], StepInfo]:
        super().reset(seed=seed)
        self.current_step = 0

        initial_state = self._select_initial_state(options)
        if (initial_state.height, initial_state.width) != (self.height, self.width):
            raise ValueError(
                f"Level shape {(initial_state.height, initial_state.width)} "
                f"does not match env grid_shape {(self.height, self.width)}."
            )

        self.engine = CatrapEngine(initial_state)
        self._clear_subgoal()

        obs = self._build_observation()
        info = self._build_info(reward_true=0.0)

        if self.render_mode == "human":
            self.render()

        return obs, info

    def step(
        self,
        action: int | np.integer,
    ) -> tuple[dict[str, NDArray[np.float32]], float, bool, bool, StepInfo]:
        if self.engine is None:
            raise RuntimeError("Call `reset()` before calling `step()`.")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        self.current_step += 1
        prev_state = self.engine.state.clone()
        curr_state = self.engine.step(Action(int(action)))

        info = self._build_info(reward_true=0.0)
        reward_shaped, reward_true = self._compute_rewards(prev_state, curr_state, info)
        info["reward_true"] = reward_true

        terminated = bool(curr_state.is_won or curr_state.is_failed or info["is_deadlock"])
        truncated = bool(not terminated and self.current_step >= self.max_steps)

        obs = self._build_observation()

        if self.render_mode == "human":
            self.render()

        return obs, float(reward_shaped), terminated, truncated, info

    def set_subgoal(
        self,
        encoded_subgoal: NDArray[np.float32],
        target_mask: NDArray[np.float32] | None = None,
        target_block_id: str | None = None,
    ) -> None:
        self._active_subgoal = np.asarray(encoded_subgoal, dtype=np.float32).reshape(
            self.subgoal_dim
        )
        self._target_block_id = target_block_id

        if target_mask is not None:
            self._target_mask = np.asarray(target_mask, dtype=np.float32).reshape(
                self.height, self.width
            )
            pos_coords = np.argwhere(self._target_mask > 0.5)
            self._target_pos = (
                (int(pos_coords[0, 0]), int(pos_coords[0, 1])) if len(pos_coords) > 0 else None
            )
        else:
            self._target_mask.fill(0.0)
            self._target_pos = None

    def render(self) -> NDArray[np.uint8] | None:
        if self.render_mode is None or self.engine is None:
            return None

        mode: RenderMode = "human" if self.render_mode == "human" else "rgb_array"
        renderer = self._renderer
        if renderer is None:
            from .renderer import PygameRenderer

            renderer = PygameRenderer(
                height=self.height,
                width=self.width,
                headless=(mode == "rgb_array"),
            )
            self._renderer = renderer

        return renderer.render_state(
            self.engine.state,
            hud_metrics={"pushes": self.engine.state.block_moves},
            mode=mode,
        )

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _select_initial_state(self, options: dict[str, int] | None) -> GridState:
        if options is not None and "level_idx" in options and self.fixed_levels:
            return self.fixed_levels[options["level_idx"]].clone()
        if self.generator is not None:
            gen_seed = int(self.np_random.integers(0, 2**31 - 1))
            initial_state, _ = self.generator.generate(seed=gen_seed)
            return initial_state
        assert self.fixed_levels is not None
        idx = int(self.np_random.integers(0, len(self.fixed_levels)))
        return self.fixed_levels[idx].clone()

    def _clear_subgoal(self) -> None:
        self._active_subgoal.fill(0.0)
        self._target_mask.fill(0.0)
        self._target_pos = None
        self._target_block_id = None

    def _build_observation(self) -> dict[str, NDArray[np.float32]]:
        assert self.engine is not None
        state = self.engine.state
        grid = np.zeros((self.num_channels, self.height, self.width), dtype=np.float32)

        grid[0] = (state.static_grid == CellType.WALL).astype(np.float32)
        grid[1] = (state.static_grid == CellType.LADDER).astype(np.float32)
        grid[2, state.player_pos[0], state.player_pos[1]] = 1.0
        grid[3] = (state.static_grid == CellType.BLOCK).astype(np.float32)
        grid[4] = (state.static_grid == CellType.EARTH_ENEMY).astype(np.float32)
        grid[5] = (state.static_grid == CellType.GHOST).astype(np.float32)
        grid[6] = self.engine.get_block_displacement_map()
        grid[7] = self._target_mask

        return {
            "grid": grid,
            "subgoal": self._active_subgoal.copy(),
        }

    def _build_info(self, reward_true: float) -> StepInfo:
        assert self.engine is not None
        state = self.engine.state

        is_deadlock = bool(state.is_failed)
        if not is_deadlock and not state.is_won and self.deadlock_analyzer is not None:
            is_deadlock = self.deadlock_analyzer.is_irreversible_deadlock(state)

        positive_targets = self._target_mask > 0.5
        subgoal_completed = False
        if np.any(positive_targets):
            if self._target_block_id is not None and self._target_block_id in state.blocks:
                br, bc = state.blocks[self._target_block_id]
                subgoal_completed = bool(positive_targets[br, bc])
            else:
                player_on_target = bool(positive_targets[state.player_pos[0], state.player_pos[1]])
                block_on_target = any(positive_targets[br, bc] for br, bc in state.blocks.values())
                subgoal_completed = player_on_target or block_on_target

        avoid_mask = self._target_mask < -0.5
        avoid_cell_violated = bool(
            np.any(avoid_mask) and any(avoid_mask[br, bc] for br, bc in state.blocks.values())
        )

        return {
            "remaining_enemies": len(state.enemies),
            "is_deadlock": is_deadlock,
            "block_moves": state.block_moves,
            "subgoal_completed": subgoal_completed,
            "avoid_cell_violated": avoid_cell_violated,
            "reward_true": reward_true,
        }

    def _subgoal_potential(self, state: GridState) -> float:
        if self._target_pos is None:
            return 0.0

        if self._target_block_id is not None and self._target_block_id in state.blocks:
            curr_r, curr_c = state.blocks[self._target_block_id]
        else:
            curr_r, curr_c = state.player_pos

        tr, tc = self._target_pos
        dist = abs(curr_r - tr) + abs(curr_c - tc)
        return -dist / float(state.height + state.width)

    def _compute_rewards(
        self,
        prev_state: GridState,
        curr_state: GridState,
        info: StepInfo,
    ) -> tuple[float, float]:
        cfg = self.reward_cfg

        reward_true = cfg.step_penalty
        enemies_killed = len(prev_state.enemies) - len(curr_state.enemies)
        if enemies_killed > 0:
            reward_true += cfg.enemy_defeated * enemies_killed

        if curr_state.is_won:
            reward_true += cfg.win_bonus
        elif curr_state.is_failed:
            reward_true += cfg.fail_penalty
        elif info["is_deadlock"]:
            reward_true += cfg.deadlock_penalty

        reward_shaped = reward_true

        if prev_state.player_pos == curr_state.player_pos and curr_state.blocks == prev_state.blocks:
            reward_shaped += cfg.noop_penalty
        if info["subgoal_completed"]:
            reward_shaped += cfg.subgoal_completed
        if info["avoid_cell_violated"]:
            reward_shaped += cfg.avoid_cell_penalty

        if not (curr_state.is_won or curr_state.is_failed or info["subgoal_completed"]):
            phi_prev = self._subgoal_potential(prev_state)
            phi_curr = self._subgoal_potential(curr_state)
            reward_shaped += cfg.shaping_scale * (cfg.gamma * phi_curr - phi_prev)

        return reward_shaped, reward_true