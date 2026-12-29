from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray


class CellType(IntEnum):
    EMPTY = 0
    WALL = 1
    LADDER = 2
    BLOCK = 3
    EARTH_ENEMY = 4
    GHOST = 5


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


_ACTION_DELTAS: dict[Action, tuple[int, int]] = {
    Action.UP: (-1, 0),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
    Action.RIGHT: (0, 1),
}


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
    block_moves: int = 0
    is_won: bool = False
    is_failed: bool = False
    events: list[str] = field(default_factory=list)

    def clone(self) -> GridState:
        return GridState(
            height=self.height,
            width=self.width,
            static_grid=self.static_grid.copy(),
            player_pos=self.player_pos,
            blocks=self.blocks.copy(),
            initial_blocks=self.initial_blocks.copy(),
            enemies=self.enemies.copy(),
            step_count=self.step_count,
            block_moves=self.block_moves,
            is_won=self.is_won,
            is_failed=self.is_failed,
            events=self.events.copy(),
        )


class CatrapEngine:
    """Deterministic grid physics and rules for simplified Catrap."""

    def __init__(self, initial_state: GridState) -> None:
        self._initial_state: GridState = initial_state.clone()
        self.state: GridState = self._initial_state.clone()

    def reset(self, initial_state: GridState | None = None) -> GridState:
        if initial_state is not None:
            self._initial_state = initial_state.clone()
        self.state = self._initial_state.clone()
        return self.state

    @staticmethod
    def _get_delta(action: Action) -> tuple[int, int]:
        return _ACTION_DELTAS[action]

    def step(self, action: Action) -> GridState:
        s = self.state
        if s.is_won or s.is_failed:
            return s

        s.step_count += 1
        s.events.clear()

        if not self.can_move(s.player_pos, action):
            return s

        dr, dc = self._get_delta(action)
        nr, nc = s.player_pos[0] + dr, s.player_pos[1] + dc

        pushed_info: tuple[str, int, int, int] | None = None
        if s.static_grid[nr, nc] == CellType.BLOCK:
            block_id = next(bid for bid, bpos in s.blocks.items() if bpos == (nr, nc))
            self._push_block(block_id, action)
            pushed_info = (block_id, nr, nc, nc + dc)
        else:
            s.player_pos = (nr, nc)

        self._resolve_enemy_interactions()
        self._apply_gravity()

        if pushed_info is not None:
            block_id, orig_r, orig_c, dest_c = pushed_info
            final_r, _ = s.blocks[block_id]
            s.events.append(f"block_pushed:{block_id}:{orig_r},{orig_c}->{final_r},{dest_c}")

        if not s.is_won and not any(self.can_move(s.player_pos, a) for a in Action):
            s.is_failed = True

        return s

    def can_move(self, pos: tuple[int, int], direction: Action) -> bool:
        s = self.state
        r_curr, c_curr = pos
        dr, dc = self._get_delta(direction)
        nr, nc = r_curr + dr, c_curr + dc

        if not (0 <= nr < s.height and 0 <= nc < s.width):
            return False

        curr_tile = s.static_grid[r_curr, c_curr]
        next_tile = s.static_grid[nr, nc]

        if next_tile == CellType.WALL:
            return False

        if direction == Action.UP and curr_tile != CellType.LADDER:
            return False

        if next_tile in (CellType.EMPTY, CellType.LADDER):
            return True

        if next_tile in (CellType.EARTH_ENEMY, CellType.GHOST):
            return direction in (Action.LEFT, Action.RIGHT)

        if next_tile == CellType.BLOCK:
            block_id = next((bid for bid, bpos in s.blocks.items() if bpos == (nr, nc)), None)
            return block_id is not None and self.can_push_block(block_id, direction)

        return False

    def can_push_block(self, block_id: str, direction: Action) -> bool:
        s = self.state
        if block_id not in s.blocks or direction not in (Action.LEFT, Action.RIGHT):
            return False

        dc = -1 if direction == Action.LEFT else 1
        br, bc = s.blocks[block_id]

        if s.player_pos != (br, bc - dc):
            return False
        if br - 1 >= 0 and s.static_grid[br - 1, bc] == CellType.BLOCK:
            return False

        dest_c = bc + dc
        if not (0 <= dest_c < s.width):
            return False

        return s.static_grid[br, dest_c] == CellType.EMPTY

    def _push_block(self, block_id: str, direction: Action) -> bool:
        s = self.state
        dc = -1 if direction == Action.LEFT else 1
        br, bc = s.blocks[block_id]
        dest_c = bc + dc

        s.static_grid[br, bc] = CellType.EMPTY
        s.static_grid[br, dest_c] = CellType.BLOCK
        s.blocks[block_id] = (br, dest_c)
        s.player_pos = (br, bc)
        s.block_moves += 1
        return True

    def _apply_gravity(self) -> None:
        s = self.state
        changed = True

        while changed:
            changed = False

            for block_id, (r, c) in sorted(s.blocks.items(), key=lambda x: x[1][0], reverse=True):
                if (
                    r + 1 < s.height
                    and s.static_grid[r + 1, c] == CellType.EMPTY
                    and s.player_pos != (r + 1, c)
                ):
                    s.static_grid[r, c] = CellType.EMPTY
                    s.static_grid[r + 1, c] = CellType.BLOCK
                    s.blocks[block_id] = (r + 1, c)
                    changed = True

            for enemy_id, (r, c) in sorted(s.enemies.items(), key=lambda x: x[1][0], reverse=True):
                if (
                    s.static_grid[r, c] == CellType.EARTH_ENEMY
                    and r + 1 < s.height
                    and s.static_grid[r + 1, c] == CellType.EMPTY
                    and s.player_pos != (r + 1, c)
                ):
                    s.static_grid[r, c] = CellType.EMPTY
                    s.static_grid[r + 1, c] = CellType.EARTH_ENEMY
                    s.enemies[enemy_id] = (r + 1, c)
                    changed = True

            pr, pc = s.player_pos
            if (
                s.static_grid[pr, pc] != CellType.LADDER
                and pr + 1 < s.height
                and s.static_grid[pr + 1, pc] == CellType.EMPTY
            ):
                s.player_pos = (pr + 1, pc)
                changed = True

    def _resolve_enemy_interactions(self) -> None:
        s = self.state
        pr, pc = s.player_pos

        eliminated_ids = [eid for eid, epos in s.enemies.items() if epos == (pr, pc)]
        for eid in eliminated_ids:
            del s.enemies[eid]
            s.events.append(f"enemy_eliminated:{eid}:{pr},{pc}")

        if eliminated_ids and s.static_grid[pr, pc] in (CellType.EARTH_ENEMY, CellType.GHOST):
            s.static_grid[pr, pc] = CellType.EMPTY

        if not s.enemies:
            s.is_won = True

    def get_block_displacement_map(self) -> NDArray[np.float32]:
        s = self.state
        disp_map = np.zeros((s.height, s.width), dtype=np.float32)

        for block_id, curr_pos in s.blocks.items():
            init_pos = s.initial_blocks.get(block_id)
            if init_pos is not None and curr_pos != init_pos:
                disp_map[curr_pos[0], curr_pos[1]] = 1.0

        return disp_map

    def clone(self) -> CatrapEngine:
        cloned = CatrapEngine.__new__(CatrapEngine)
        cloned._initial_state = self._initial_state.clone()
        cloned.state = self.state.clone()
        return cloned