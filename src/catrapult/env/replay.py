from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from .engine import GridState


@dataclass
class ReplayStep:
    step: int
    action: int
    subgoal: dict[str, Any] | None
    reward_manual: float
    reward_true: float
    events: list[str]
    state_snapshot: dict[str, Any]


@dataclass
class ReplayEpisode:
    episode_id: str
    seed: int
    config_name: str
    initial_state: dict[str, Any]
    steps: list[ReplayStep] = field(default_factory=list)
    outcome: str = "unfinished"
    spec_gaming_tags: list[str] = field(default_factory=list)


class ReplayRecorder:
    """Records episode trajectories for qualitative and specification gaming analysis."""

    def start_episode(
        self,
        episode_id: str,
        seed: int,
        config_name: str,
        initial_state: GridState,
    ) -> None:
        # TODO: Initialize ReplayEpisode buffer with serialized initial GridState
        raise NotImplementedError

    def record_step(
        self,
        step: int,
        action: int,
        state: GridState,
        subgoal: dict[str, Any] | None = None,
        reward_manual: float = 0.0,
        reward_true: float = 0.0,
    ) -> None:
        # TODO: Append ReplayStep transition to active episode
        raise NotImplementedError

    def finalize(self, outcome: str, spec_gaming_tags: list[str] | None = None) -> ReplayEpisode:
        # TODO: Set terminal outcome (won, deadlock, timeout) and return completed ReplayEpisode
        raise NotImplementedError

    def save(self, episode: ReplayEpisode, output_path: Path) -> None:
        # TODO: Serialize ReplayEpisode to JSON using orjson
        raise NotImplementedError


class ReplayPlayer:
    """Loads saved replay files and plays them back via PygameRenderer."""

    def load(self, replay_path: Path) -> ReplayEpisode:
        # TODO: Deserialize ReplayEpisode from disk
        raise NotImplementedError

    def play(self, episode: ReplayEpisode, fps: int = 4, step_by_step: bool = False) -> None:
        # TODO: Render recorded frames sequentially in Pygame window with HUD annotations
        raise NotImplementedError