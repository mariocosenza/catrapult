from __future__ import annotations

from .engine import GridState


class DeadlockAnalyzer:
    """Reachability graph and irreversible configuration analyzer (backed by rustworkx)."""

    def compute_reachable_cells(self, state: GridState) -> set[tuple[int, int]]:
        # TODO: Build directed traversal graph over platforms, ladders, gravity drops, and blocks
        raise NotImplementedError

    def get_reachable_enemies(self, state: GridState) -> list[str]:
        # TODO: Return IDs of active enemies reachable from state.player_pos
        raise NotImplementedError

    def is_block_permanently_stuck(self, state: GridState, block_id: str) -> bool:
        # TODO: Check if block is wedged against walls, obstacles, or map borders
        raise NotImplementedError

    def is_irreversible_deadlock(self, state: GridState) -> bool:
        # TODO: Determine if any remaining enemy is permanently unreachable given current block layout
        raise NotImplementedError

    def simulates_to_deadlock(
        self,
        state: GridState,
        block_id: str,
        target_pos: tuple[int, int],
    ) -> bool:
        # TODO: Test whether moving block_id to target_pos breaks reachability to remaining enemies
        raise NotImplementedError