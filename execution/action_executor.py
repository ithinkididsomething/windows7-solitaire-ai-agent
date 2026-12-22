"""Executes validated Klondike moves against the real Windows 7 Solitaire window."""

from __future__ import annotations

import time
from dataclasses import dataclass

from config.settings import ExecutionConfig
from engine.game_state import GameState, Move
from engine.rules import is_valid_move
from execution.mouse_controller import MouseController
from perception.state_reconstruction import ReconstructionResult


@dataclass
class ExecutionOutcome:
    issued: bool
    reason: str
    start_pos: tuple[int, int] | None = None
    end_pos: tuple[int, int] | None = None


class ActionExecutor:
    """Translates validated logical Move objects into physical mouse interactions."""

    def __init__(
        self,
        mouse: MouseController | None = None,
        config: ExecutionConfig | None = None,
    ) -> None:
        self.config = config or ExecutionConfig()
        self.mouse = mouse or MouseController(config=self.config)

    def execute(
        self,
        state: GameState,
        move: Move,
        reconstruction: ReconstructionResult,
    ) -> ExecutionOutcome:
        # Independent rule check before every single mouse interaction.
        if not is_valid_move(state, move):
            return ExecutionOutcome(issued=False, reason=f"Refused unvalidated/illegal move: {move}")

        if move.kind in ("draw_stock", "recycle_stock"):
            sx, sy = reconstruction.card_screen_center("stock", 0)
            self.mouse.click(sx, sy)
            time.sleep(self.config.stock_click_wait_seconds)
            return ExecutionOutcome(issued=True, reason="clicked_stock", start_pos=(sx, sy))

        if move.kind in ("tableau_to_foundation", "waste_to_foundation"):
            sx, sy = reconstruction.card_screen_center(
                move.source_pile, move.source_index, move.card_index
            )
            dx, dy = reconstruction.card_screen_center("foundation", move.dest_index)
            self.mouse.drag(sx, sy, dx, dy)
            time.sleep(self.config.animation_wait_seconds)
            return ExecutionOutcome(issued=True, reason="dragged_to_foundation", start_pos=(sx, sy), end_pos=(dx, dy))

        if move.kind in ("tableau_to_tableau", "waste_to_tableau", "foundation_to_tableau"):
            sx, sy = reconstruction.card_screen_center(
                move.source_pile, move.source_index, move.card_index
            )
            dx, dy = reconstruction.card_screen_center("tableau", move.dest_index)
            self.mouse.drag(sx, sy, dx, dy)
            time.sleep(self.config.animation_wait_seconds)
            return ExecutionOutcome(issued=True, reason="dragged_to_tableau", start_pos=(sx, sy), end_pos=(dx, dy))

        return ExecutionOutcome(issued=False, reason=f"Unsupported move kind: {move.kind}")
