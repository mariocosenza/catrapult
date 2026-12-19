from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .engine import GridState


class PygameRenderer:
    """2D Pygame visualizer for live debugging and episode replays."""

    def __init__(self, height: int, width: int, tile_size: int = 48, fps: int = 10) -> None:
        # TODO: Configure headless SDL driver when needed, initialize Pygame surface, palette, and fonts
        raise NotImplementedError

    def render_state(
        self,
        state: GridState,
        subgoal_info: dict | None = None,
        hud_metrics: dict | None = None,
        mode: str = "human",
    ) -> NDArray[np.uint8] | None:
        # TODO: Draw static tiles, entities, displaced block highlights, and subgoal/reward HUD
        raise NotImplementedError

    def poll_manual_action(self) -> int | None:
        # TODO: Translate keyboard input events into discrete Action values
        raise NotImplementedError

    def close(self) -> None:
        # TODO: Shut down Pygame display cleanly
        raise NotImplementedError