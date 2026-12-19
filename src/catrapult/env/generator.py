from __future__ import annotations

from dataclasses import dataclass
from .engine import Action, GridState


@dataclass
class LevelGenConfig:
    height: int = 8
    width: int = 10
    num_platforms: int = 3
    num_ladders: int = 4
    num_blocks: int = 2
    num_obstacles: int = 2
    num_enemies: int = 2
    require_block_push: bool = True
    max_generation_attempts: int = 100


class AStarSolver:
    """A* state-space planner used to verify level solvability."""

    def __init__(self, max_expansions: int = 25_000) -> None:
        # TODO: Initialize search budget and DeadlockAnalyzer pruning helper
        raise NotImplementedError

    def heuristic(self, state: GridState) -> float:
        # TODO: Compute admissible lower-bound distance to clear all remaining enemies
        raise NotImplementedError

    def state_key(self, state: GridState) -> tuple:
        # TODO: Build canonical hashable tuple (player_pos, sorted blocks, sorted enemies)
        raise NotImplementedError

    def solve(self, initial_state: GridState) -> list[Action] | None:
        # TODO: Run A* with deadlock pruning; return winning Action sequence or None
        raise NotImplementedError


class LevelGenerator:
    """Procedural/parametric generator for solvable train and unseen evaluation levels."""

    def __init__(self, config: LevelGenConfig, solver: AStarSolver | None = None) -> None:
        # TODO: Store LevelGenConfig and AStarSolver verifier
        raise NotImplementedError

    def generate(self, seed: int) -> tuple[GridState, list[Action]]:
        # TODO: Sample candidate levels until AStarSolver confirms solvability (and block push requirement)
        raise NotImplementedError

    def generate_split(
        self,
        train_seeds: list[int],
        eval_seeds: list[int],
    ) -> tuple[list[GridState], list[GridState]]:
        # TODO: Build disjoint training and unseen evaluation level sets
        raise NotImplementedError

    def _sample_candidate_layout(self, seed: int) -> GridState:
        # TODO: Procedurally place walls, platforms, ladders, obstacles, blocks, player, and enemies
        raise NotImplementedError