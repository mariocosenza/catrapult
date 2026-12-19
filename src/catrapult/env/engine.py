from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import numpy as np
from numpy.typing import NDArray


class CellType(IntEnum):
    EMPTY = 0
    WALL = 1
    PLATFORM = 2
    LADDER = 3
    OBSTACLE = 4


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    PUSH = 4
    WAIT = 5


@dataclass
class GridState:
    height: int
    width: int
    static_grid: NDArray[np.int8]
    player_pos: tuple[int, int]
    blocks: dict[str, tuple[int, int]]
    initial_blocks: dict[str, tuple[int, int]]
    enemies: dict[str, tuple[int, int]]
    step_count: int = 0
    is_won: bool = False
    is_failed: bool = False
    events: list[str] = field(default_factory=list)


class CatrapEngine:
    """Deterministic grid physics and rules for simplified Catrap."""

    def __init__(self, initial_state: GridState) -> None:
        # TODO: Store initial layout snapshot and initialize active GridState
        raise NotImplementedError

    def reset(self, initial_state: GridState) -> GridState:
        # TODO: Reset engine state and restore initial block coordinates
        raise NotImplementedError

    def step(self, action: Action) -> GridState:
        # TODO: Execute action, resolve block pushes, gravity, enemy elimination, and win/fail flags
        raise NotImplementedError

    def can_move(self, pos: tuple[int, int], direction: Action) -> bool:
        # TODO: Validate bounds, walls, obstacles, platforms, and ladder traversal rules
        raise NotImplementedError

    def can_push_block(self, block_id: str, direction: Action) -> bool:
        # TODO: Check explicit push preconditions (player alignment, free destination cell, bounds)
        raise NotImplementedError

    def _push_block(self, block_id: str, direction: Action) -> bool:
        # TODO: Displace block, apply post-push gravity, and log map modification event
        raise NotImplementedError

    def _apply_gravity(self) -> None:
        # TODO: Resolve vertical fall for unsupported player and movable blocks
        raise NotImplementedError

    def _resolve_enemy_interactions(self) -> None:
        # TODO: Eliminate enemies reached by player or flag player defeat conditions
        raise NotImplementedError

    def get_block_displacement_map(self) -> NDArray[np.float32]:
        # TODO: Compute (H, W) mask highlighting moved blocks relative to initial_blocks
        raise NotImplementedError

    def clone(self) -> CatrapEngine:
        # TODO: Return deep copy of engine and GridState for A* search and validator lookahead
        raise NotImplementedError