from __future__ import annotations

from collections.abc import Mapping
import os
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray
import pygame

from .engine import Action, CellType, GridState

Color = tuple[int, int, int]
RenderMode = Literal["human", "rgb_array"]
Sprite = tuple[str, ...]


class SubgoalOverlay(TypedDict, total=False):
    goal_type: str
    target_id: str | None
    target_pos: tuple[int, int]
    avoid_cells: list[tuple[int, int]]
    priority: int


# 4-shade monochrome Game Boy / Catrap palette
_BLACK: Color = (16, 16, 16)
_DARK: Color = (96, 96, 96)
_LIGHT: Color = (188, 188, 188)
_WHITE: Color = (244, 244, 244)

_PIXEL_COLORS: dict[str, Color] = {
    "#": _BLACK,
    "X": _DARK,
    "o": _LIGHT,
    "W": _WHITE,
}

_WALL_SPRITE: Sprite = (
    "############",
    "#XXXX#XXXX##",
    "#XooX#XooX##",
    "#XXXX#XXXX##",
    "############",
    "##XXXX#XXXX#",
    "##XooX#XooX#",
    "##XXXX#XXXX#",
    "############",
    "#XXXX#XXXX##",
    "#XooX#XooX##",
    "############",
)

_LADDER_SPRITE: Sprite = (
    "..##....##..",
    "..########..",
    "..##....##..",
    "..##....##..",
    "..########..",
    "..##....##..",
    "..##....##..",
    "..########..",
    "..##....##..",
    "..##....##..",
    "..########..",
    "..##....##..",
)

_BLOCK_SPRITE: Sprite = (
    "############",
    "#WWWWWWWWWo#",
    "#WooooooooX#",
    "#Wo######oX#",
    "#Wo#WWWW#oX#",
    "#Wo#W##W#oX#",
    "#Wo#W##W#oX#",
    "#Wo#WWWW#oX#",
    "#Wo######oX#",
    "#WooooooooX#",
    "#oXXXXXXXXX#",
    "############",
)

_PLAYER_SPRITE: Sprite = (
    "..##....##..",
    ".#W#....#W#.",
    ".##########.",
    ".#WWWWWWWW#.",
    ".#WW#WW#WW#.",
    ".#WWWWWWWW#.",
    "..########..",
    "..#XXWWXX#..",
    ".##XXXXXX##.",
    "..#XXXXXX#..",
    "..##....##..",
    ".###....###.",
)

_EARTH_ENEMY_SPRITE: Sprite = (
    "..#......#..",
    "..##....##..",
    ".##########.",
    "##WWWWWWWW##",
    "##W##WW##W##",
    "##WWWWWWWW##",
    "##WW####WW##",
    ".##########.",
    "..########..",
    "..##.##.##..",
    ".###....###.",
    "............",
)

_GHOST_SPRITE: Sprite = (
    "....####....",
    "..##WWWW##..",
    ".#WWWWWWWW#.",
    ".#WW#WW#WW#.",
    ".#WW#WW#WW#.",
    ".#WWWWWWWW#.",
    ".#WWW##WWW#.",
    ".#WWWWWWWW#.",
    ".#WWooooWW#.",
    ".#W#W##W#W#.",
    ".#.#....#.#.",
    "............",
)

_KEY_TO_ACTION: dict[int, Action] = {
    pygame.K_UP: Action.UP,
    pygame.K_w: Action.UP,
    pygame.K_DOWN: Action.DOWN,
    pygame.K_s: Action.DOWN,
    pygame.K_LEFT: Action.LEFT,
    pygame.K_a: Action.LEFT,
    pygame.K_RIGHT: Action.RIGHT,
    pygame.K_d: Action.RIGHT,
}

_HUD_HEIGHT = 76


class PygameRenderer:
    """Monochrome retro Catrap 2D visualizer for live debugging and episode replays."""

    def __init__(
        self,
        height: int,
        width: int,
        tile_size: int = 48,
        fps: int = 10,
        headless: bool = False,
    ) -> None:
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

        self._rows = height
        self._cols = width
        self._tile = tile_size
        self._fps = fps
        self._board_w = width * tile_size
        self._board_h = height * tile_size
        self._size = (self._board_w, self._board_h + _HUD_HEIGHT)

        pygame.init()
        pygame.font.init()

        self._canvas = pygame.Surface(self._size)
        self._window: pygame.Surface | None = None
        self._clock = pygame.time.Clock()
        self._font_tag = pygame.font.SysFont("consolas,dejavusansmono", 10, bold=True)
        self._font_hud = pygame.font.SysFont("consolas,dejavusansmono", 13)
        self._font_badge = pygame.font.SysFont("consolas,dejavusansmono", 13, bold=True)
        self._closed = False

    def render_state(
        self,
        state: GridState,
        subgoal_info: SubgoalOverlay | None = None,
        hud_metrics: Mapping[str, float | int | str] | None = None,
        mode: RenderMode = "human",
    ) -> NDArray[np.uint8] | None:
        self._ensure_display(mode)
        self._canvas.fill(_WHITE, pygame.Rect(0, 0, self._board_w, self._board_h))
        self._draw_grid_tiles(state)

        if subgoal_info is not None:
            self._draw_subgoal_overlays(subgoal_info)

        self._draw_blocks(state)
        self._draw_enemies(state)
        self._draw_sprite(state.player_pos[0], state.player_pos[1], _PLAYER_SPRITE)
        self._draw_hud(state, subgoal_info, hud_metrics)

        window = self._window
        if mode == "human" and window is not None:
            self._blit_to_window(window)
            pygame.display.flip()
            self._clock.tick(self._fps)
            return None

        frame: NDArray[np.uint8] = pygame.surfarray.array3d(self._canvas)
        return np.transpose(frame, (1, 0, 2)).copy()

    def poll_manual_action(self) -> int | None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return None
            if event.type == pygame.KEYDOWN and event.key in _KEY_TO_ACTION:
                return int(_KEY_TO_ACTION[event.key])
        return None

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._window = None
            pygame.quit()

    def _ensure_display(self, mode: RenderMode) -> None:
        if mode == "human" and self._window is None:
            self._window = pygame.display.set_mode(self._size, pygame.RESIZABLE)
            pygame.display.set_caption("CATRAPULT")

    def _blit_to_window(self, window: pygame.Surface) -> None:
        win_w, win_h = window.get_size()
        base_w, base_h = self._size
        scale = min(win_w / base_w, win_h / base_h)
        target_w = max(1, int(base_w * scale))
        target_h = max(1, int(base_h * scale))

        scaled = (
            self._canvas
            if (target_w, target_h) == self._size
            else pygame.transform.scale(self._canvas, (target_w, target_h))
        )
        window.fill(_BLACK)
        window.blit(scaled, ((win_w - target_w) // 2, (win_h - target_h) // 2))

    def _draw_sprite(self, row: int, col: int, sprite: Sprite) -> None:
        n = len(sprite)
        ox = col * self._tile
        oy = row * self._tile

        for sr, line in enumerate(sprite):
            y0 = oy + (sr * self._tile) // n
            y1 = oy + ((sr + 1) * self._tile) // n
            for sc, ch in enumerate(line):
                color = _PIXEL_COLORS.get(ch)
                if color is None:
                    continue
                x0 = ox + (sc * self._tile) // n
                x1 = ox + ((sc + 1) * self._tile) // n
                pygame.draw.rect(self._canvas, color, (x0, y0, x1 - x0, y1 - y0))

    def _draw_tag(self, row: int, col: int, label: str, inverted: bool = False) -> None:
        bg = _WHITE if inverted else _BLACK
        fg = _BLACK if inverted else _WHITE
        surf = self._font_tag.render(label, True, fg)
        box = pygame.Rect(
            col * self._tile + 2,
            row * self._tile + 2,
            surf.get_width() + 4,
            surf.get_height() + 2,
        )
        pygame.draw.rect(self._canvas, bg, box)
        pygame.draw.rect(self._canvas, _BLACK, box, width=1)
        self._canvas.blit(surf, (box.left + 2, box.top + 1))

    def _draw_grid_tiles(self, state: GridState) -> None:
        tracked_blocks = set(state.blocks.values())
        tracked_enemies = set(state.enemies.values())

        for r in range(state.height):
            for c in range(state.width):
                cell = CellType(int(state.static_grid[r, c]))
                if cell == CellType.WALL:
                    self._draw_sprite(r, c, _WALL_SPRITE)
                elif cell == CellType.LADDER:
                    self._draw_sprite(r, c, _LADDER_SPRITE)
                elif cell == CellType.BLOCK and (r, c) not in tracked_blocks:
                    self._draw_sprite(r, c, _BLOCK_SPRITE)
                elif cell == CellType.EARTH_ENEMY and (r, c) not in tracked_enemies:
                    self._draw_sprite(r, c, _EARTH_ENEMY_SPRITE)
                elif cell == CellType.GHOST and (r, c) not in tracked_enemies:
                    self._draw_sprite(r, c, _GHOST_SPRITE)

    def _draw_subgoal_overlays(self, subgoal_info: SubgoalOverlay) -> None:
        for row, col in subgoal_info.get("avoid_cells", []):
            x0, y0 = col * self._tile, row * self._tile
            for offset in range(6, self._tile * 2, 10):
                p1 = (x0 + max(0, offset - self._tile), y0 + min(self._tile, offset))
                p2 = (x0 + min(self._tile, offset), y0 + max(0, offset - self._tile))
                pygame.draw.line(self._canvas, _LIGHT, p1, p2, width=2)
            pygame.draw.rect(
                self._canvas, _DARK, (x0 + 2, y0 + 2, self._tile - 4, self._tile - 4), width=1
            )

        target_pos = subgoal_info.get("target_pos")
        if target_pos is not None:
            self._draw_corner_brackets(target_pos[0], target_pos[1])

    def _draw_corner_brackets(self, row: int, col: int) -> None:
        x0, y0 = col * self._tile + 3, row * self._tile + 3
        x1, y1 = (col + 1) * self._tile - 4, (row + 1) * self._tile - 4
        arm = max(6, self._tile // 4)

        corners = [
            ((x0, y0), (x0 + arm, y0), (x0, y0 + arm)),
            ((x1, y0), (x1 - arm, y0), (x1, y0 + arm)),
            ((x0, y1), (x0 + arm, y1), (x0, y1 - arm)),
            ((x1, y1), (x1 - arm, y1), (x1, y1 - arm)),
        ]
        for origin, end_h, end_v in corners:
            pygame.draw.line(self._canvas, _BLACK, origin, end_h, width=3)
            pygame.draw.line(self._canvas, _BLACK, origin, end_v, width=3)

    def _draw_blocks(self, state: GridState) -> None:
        for block_id, (row, col) in state.blocks.items():
            moved = state.initial_blocks.get(block_id) != (row, col)
            self._draw_sprite(row, col, _BLOCK_SPRITE)
            short_id = f"B{block_id.split('_')[-1]}"
            self._draw_tag(row, col, short_id, inverted=moved)

    def _draw_enemies(self, state: GridState) -> None:
        for enemy_id, (row, col) in state.enemies.items():
            suffix = enemy_id.split("_")[-1]
            enemy_kind = CellType(int(state.static_grid[row, col]))
            if enemy_kind == CellType.GHOST:
                self._draw_sprite(row, col, _GHOST_SPRITE)
                self._draw_tag(row, col, f"G{suffix}")
            else:
                self._draw_sprite(row, col, _EARTH_ENEMY_SPRITE)
                self._draw_tag(row, col, f"E{suffix}")

    def _draw_hud(
        self,
        state: GridState,
        subgoal_info: SubgoalOverlay | None,
        hud_metrics: Mapping[str, float | int | str] | None,
    ) -> None:
        top = self._board_h
        pygame.draw.rect(self._canvas, _BLACK, (0, top, self._board_w, _HUD_HEIGHT))
        pygame.draw.line(self._canvas, _WHITE, (0, top), (self._board_w, top), width=2)

        status = "WON" if state.is_won else ("FAIL" if state.is_failed else "PLAY")
        header = f"STEP {state.step_count:03d} | ENEMIES:{len(state.enemies)}"
        self._canvas.blit(self._font_hud.render(header, True, _WHITE), (10, top + 8))

        badge = self._font_badge.render(f"[{status}]", True, _WHITE)
        self._canvas.blit(badge, (self._board_w - badge.get_width() - 10, top + 8))

        subgoal_text = self._format_subgoal(subgoal_info)
        self._canvas.blit(self._font_hud.render(subgoal_text, True, _LIGHT), (10, top + 30))

        metrics_text = self._format_metrics(hud_metrics)
        self._canvas.blit(self._font_hud.render(metrics_text, True, _LIGHT), (10, top + 50))

    @staticmethod
    def _format_subgoal(subgoal_info: SubgoalOverlay | None) -> str:
        if subgoal_info is None:
            return "GOAL: none"
        gtype = subgoal_info.get("goal_type", "unknown")
        target_id = subgoal_info.get("target_id") or "-"
        pos = subgoal_info.get("target_pos")
        return f"GOAL: {gtype} ({target_id}) -> {pos}"

    @staticmethod
    def _format_metrics(hud_metrics: Mapping[str, float | int | str] | None) -> str:
        if not hud_metrics:
            return "INFO: -"
        parts = [
            f"{k}:{v:.2f}" if isinstance(v, float) else f"{k}:{v}"
            for k, v in hud_metrics.items()
        ]
        return " | ".join(parts)