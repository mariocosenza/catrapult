from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Literal, TypedDict, cast

import duckdb
import numpy as np
import pygame

from .engine import GridState
from .renderer import PygameRenderer, SubgoalOverlay

Outcome = Literal["unfinished", "won", "failed", "deadlock", "timeout"]
Pos = tuple[int, int]
Metrics = dict[str, float | int | str]
Frame = tuple[GridState, SubgoalOverlay | None, Metrics]

SummaryRow = tuple[str, int, str, Outcome, int, float, list[str] | None]
EpisodeRow = tuple[str, int, str, Outcome, list[str] | None, str]
StepRow = tuple[int, int, str | None, float, float, list[str] | None, str]

_CREATE_EPISODES_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    episode_id VARCHAR PRIMARY KEY,
    seed INTEGER NOT NULL,
    config_name VARCHAR NOT NULL,
    outcome VARCHAR NOT NULL,
    spec_gaming_tags VARCHAR[] NOT NULL,
    initial_state JSON NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
"""

_CREATE_STEPS_SQL = """
CREATE TABLE IF NOT EXISTS steps (
    episode_id VARCHAR NOT NULL,
    step INTEGER NOT NULL,
    action INTEGER NOT NULL,
    subgoal JSON,
    reward_manual DOUBLE NOT NULL,
    reward_true DOUBLE NOT NULL,
    events VARCHAR[] NOT NULL,
    state_snapshot JSON NOT NULL,
    PRIMARY KEY (episode_id, step)
)
"""

_UPSERT_EPISODE_SQL = """
INSERT OR REPLACE INTO episodes
    (episode_id, seed, config_name, outcome, spec_gaming_tags, initial_state)
VALUES (?, ?, ?, ?, ?, ?)
"""

_INSERT_STEP_SQL = """
INSERT INTO steps
    (episode_id, step, action, subgoal, reward_manual, reward_true, events, state_snapshot)
VALUES (?, ?, ?, ?, ?, ?, ?, ?)
"""

_LIST_EPISODES_SQL = """
SELECT
    e.episode_id,
    e.seed,
    e.config_name,
    e.outcome,
    COUNT(s.step) AS num_steps,
    COALESCE(SUM(s.reward_true), 0.0) AS total_reward_true,
    e.spec_gaming_tags
FROM episodes e
LEFT JOIN steps s ON e.episode_id = s.episode_id
{where}
GROUP BY e.episode_id, e.seed, e.config_name, e.outcome, e.spec_gaming_tags
ORDER BY e.episode_id
"""

_SELECT_EPISODE_SQL = """
SELECT episode_id, seed, config_name, outcome, spec_gaming_tags, initial_state
FROM episodes
WHERE episode_id = ?
"""

_SELECT_STEPS_SQL = """
SELECT step, action, subgoal, reward_manual, reward_true, events, state_snapshot
FROM steps
WHERE episode_id = ?
ORDER BY step ASC
"""


class GridStateSnapshot(TypedDict):
    height: int
    width: int
    static_grid: list[list[int]]
    player_pos: Pos
    blocks: dict[str, Pos]
    initial_blocks: dict[str, Pos]
    enemies: dict[str, Pos]
    step_count: int
    block_moves: int
    is_won: bool
    is_failed: bool


class EpisodeSummary(TypedDict):
    episode_id: str
    seed: int
    config_name: str
    outcome: Outcome
    num_steps: int
    total_reward_true: float
    spec_gaming_tags: list[str]


@dataclass
class ReplayStep:
    step: int
    action: int
    subgoal: SubgoalOverlay | None
    reward_manual: float
    reward_true: float
    events: list[str]
    state_snapshot: GridStateSnapshot


@dataclass
class ReplayEpisode:
    episode_id: str
    seed: int
    config_name: str
    initial_state: GridStateSnapshot
    steps: list[ReplayStep] = field(default_factory=list)
    outcome: Outcome = "unfinished"
    spec_gaming_tags: list[str] = field(default_factory=list)


def init_replay_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Create normalized `episodes` and `steps` tables if they do not exist."""
    conn.execute(_CREATE_EPISODES_SQL)
    conn.execute(_CREATE_STEPS_SQL)


def serialize_grid_state(state: GridState) -> GridStateSnapshot:
    """Convert a GridState into a JSON-serializable snapshot."""
    return GridStateSnapshot(
        height=state.height,
        width=state.width,
        static_grid=state.static_grid.astype(int).tolist(),
        player_pos=_pos(state.player_pos),
        blocks=_pos_map(state.blocks),
        initial_blocks=_pos_map(state.initial_blocks),
        enemies=_pos_map(state.enemies),
        step_count=state.step_count,
        block_moves=state.block_moves,
        is_won=state.is_won,
        is_failed=state.is_failed,
    )


def deserialize_grid_state(snapshot: GridStateSnapshot) -> GridState:
    """Reconstruct a GridState from a stored snapshot."""
    return GridState(
        height=snapshot["height"],
        width=snapshot["width"],
        static_grid=np.asarray(snapshot["static_grid"], dtype=np.int8),
        player_pos=_pos(snapshot["player_pos"]),
        blocks=_pos_map(snapshot["blocks"]),
        initial_blocks=_pos_map(snapshot["initial_blocks"]),
        enemies=_pos_map(snapshot["enemies"]),
        step_count=snapshot["step_count"],
        block_moves=snapshot["block_moves"],
        is_won=snapshot["is_won"],
        is_failed=snapshot["is_failed"],
    )


def _pos(pair: Sequence[int]) -> Pos:
    return int(pair[0]), int(pair[1])


def _pos_map(mapping: Mapping[str, Sequence[int]]) -> dict[str, Pos]:
    return {k: _pos(v) for k, v in mapping.items()}


def _parse_snapshot(raw_json: str) -> GridStateSnapshot:
    data = cast(GridStateSnapshot, json.loads(raw_json))
    data["player_pos"] = _pos(data["player_pos"])
    data["blocks"] = _pos_map(data["blocks"])
    data["initial_blocks"] = _pos_map(data["initial_blocks"])
    data["enemies"] = _pos_map(data["enemies"])
    return data


def _parse_subgoal(raw_json: str | None) -> SubgoalOverlay | None:
    if raw_json is None:
        return None
    data = cast(SubgoalOverlay, json.loads(raw_json))
    if "target_pos" in data:
        data["target_pos"] = _pos(data["target_pos"])
    if "avoid_cells" in data:
        data["avoid_cells"] = [_pos(cell) for cell in data["avoid_cells"]]
    return data


def _build_episode_filters(
    config_name: str | None,
    outcome: Outcome | None,
) -> tuple[str, list[str]]:
    clauses: list[str] = []
    params: list[str] = []
    if config_name is not None:
        clauses.append("e.config_name = ?")
        params.append(config_name)
    if outcome is not None:
        clauses.append("e.outcome = ?")
        params.append(outcome)
    return (f"WHERE {' AND '.join(clauses)}" if clauses else ""), params


def _row_to_summary(row: SummaryRow) -> EpisodeSummary:
    episode_id, seed, config_name, outcome, num_steps, reward_true, tags = row
    return EpisodeSummary(
        episode_id=episode_id,
        seed=seed,
        config_name=config_name,
        outcome=outcome,
        num_steps=num_steps,
        total_reward_true=reward_true,
        spec_gaming_tags=list(tags) if tags else [],
    )


def _row_to_step(row: StepRow) -> ReplayStep:
    step, action, subgoal_json, reward_manual, reward_true, events, snapshot_json = row
    return ReplayStep(
        step=step,
        action=action,
        subgoal=_parse_subgoal(subgoal_json),
        reward_manual=reward_manual,
        reward_true=reward_true,
        events=list(events) if events else [],
        state_snapshot=_parse_snapshot(snapshot_json),
    )


def _iter_frames(episode: ReplayEpisode, init_state: GridState) -> Iterator[Frame]:
    yield init_state, None, {"ep": episode.episode_id, "outcome": episode.outcome}
    for s in episode.steps:
        metrics: Metrics = {"act": s.action, "r_true": s.reward_true, "r_man": s.reward_manual}
        yield deserialize_grid_state(s.state_snapshot), s.subgoal, metrics


class ReplayRecorder:
    """Records episode trajectories and persists them to a DuckDB database."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(db_path))
        init_replay_schema(self._conn)
        self._active: ReplayEpisode | None = None

    def start_episode(
        self,
        episode_id: str,
        seed: int,
        config_name: str,
        initial_state: GridState,
    ) -> None:
        self._active = ReplayEpisode(
            episode_id=episode_id,
            seed=seed,
            config_name=config_name,
            initial_state=serialize_grid_state(initial_state),
        )

    def record_step(
        self,
        step: int,
        action: int,
        state: GridState,
        subgoal: SubgoalOverlay | None = None,
        reward_manual: float = 0.0,
        reward_true: float = 0.0,
    ) -> None:
        if self._active is None:
            raise RuntimeError("Call `start_episode()` before `record_step()`.")
        self._active.steps.append(
            ReplayStep(
                step=step,
                action=action,
                subgoal=subgoal,
                reward_manual=float(reward_manual),
                reward_true=float(reward_true),
                events=list(state.events),
                state_snapshot=serialize_grid_state(state),
            )
        )

    def finalize(
        self,
        outcome: Outcome,
        spec_gaming_tags: list[str] | None = None,
    ) -> ReplayEpisode:
        if self._active is None:
            raise RuntimeError("No active episode to finalize.")
        episode = self._active
        episode.outcome = outcome
        episode.spec_gaming_tags = list(spec_gaming_tags) if spec_gaming_tags else []
        self._active = None
        return episode

    def save(self, episode: ReplayEpisode) -> None:
        self._conn.execute("BEGIN TRANSACTION")
        try:
            self._conn.execute(_UPSERT_EPISODE_SQL, self._episode_params(episode))
            self._conn.execute("DELETE FROM steps WHERE episode_id = ?", [episode.episode_id])
            if episode.steps:
                rows = [self._step_params(episode.episode_id, s) for s in episode.steps]
                self._conn.executemany(_INSERT_STEP_SQL, rows)
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def _episode_params(ep: ReplayEpisode) -> tuple[object, ...]:
        return (
            ep.episode_id,
            ep.seed,
            ep.config_name,
            ep.outcome,
            ep.spec_gaming_tags,
            json.dumps(ep.initial_state),
        )

    @staticmethod
    def _step_params(episode_id: str, s: ReplayStep) -> tuple[object, ...]:
        return (
            episode_id,
            s.step,
            s.action,
            json.dumps(s.subgoal) if s.subgoal is not None else None,
            s.reward_manual,
            s.reward_true,
            s.events,
            json.dumps(s.state_snapshot),
        )


class ReplayPlayer:
    """Queries saved replays from DuckDB and plays them back via PygameRenderer."""

    def __init__(self, db_path: Path) -> None:
        self._conn = duckdb.connect(str(db_path), read_only=True)

    def list_episodes(
        self,
        config_name: str | None = None,
        outcome: Outcome | None = None,
    ) -> list[EpisodeSummary]:
        where_sql, params = _build_episode_filters(config_name, outcome)
        query = _LIST_EPISODES_SQL.format(where=where_sql)
        rows = cast(list[SummaryRow], self._conn.execute(query, params).fetchall())
        return [_row_to_summary(row) for row in rows]

    def load(self, episode_id: str) -> ReplayEpisode:
        ep_row = cast(
            EpisodeRow | None,
            self._conn.execute(_SELECT_EPISODE_SQL, [episode_id]).fetchone(),
        )
        if ep_row is None:
            raise KeyError(f"Episode not found: {episode_id}")

        ep_id, seed, config_name, outcome, tags, init_json = ep_row
        step_rows = cast(
            list[StepRow],
            self._conn.execute(_SELECT_STEPS_SQL, [episode_id]).fetchall(),
        )
        return ReplayEpisode(
            episode_id=ep_id,
            seed=seed,
            config_name=config_name,
            outcome=outcome,
            spec_gaming_tags=list(tags) if tags else [],
            initial_state=_parse_snapshot(init_json),
            steps=[_row_to_step(row) for row in step_rows],
        )

    def play(self, episode: ReplayEpisode, fps: int = 4, step_by_step: bool = False) -> None:
        init_state = deserialize_grid_state(episode.initial_state)
        renderer = PygameRenderer(height=init_state.height, width=init_state.width, fps=fps)
        try:
            for state, subgoal, metrics in _iter_frames(episode, init_state):
                renderer.render_state(state, subgoal_info=subgoal, hud_metrics=metrics, mode="human")
                keep_going = self._wait_for_advance() if step_by_step else self._poll_continue()
                if not keep_going:
                    break
        finally:
            renderer.close()

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def _poll_continue() -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                return False
        return True

    @staticmethod
    def _wait_for_advance() -> bool:
        while True:
            event = pygame.event.wait()
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key in (pygame.K_SPACE, pygame.K_RIGHT, pygame.K_RETURN):
                    return True