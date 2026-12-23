"""Executes validated Klondike moves against the real Windows 7 Solitaire window."""

from __future__ import annotations

import time
from dataclasses import dataclass

from config.settings import ExecutionConfig
from engine.game_state import GameState, Move
from engine.rules import is_valid_move
from execution.mouse_controller import MouseController
from perception.screen_capture import Rect, capture_rect, wait_until_rect_settled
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
            b = reconstruction.board
            roi = Rect(
                max(0, reconstruction.origin_x + b.stock_box.x - 10),
                max(0, reconstruction.origin_y + b.stock_box.y - 10),
                max(1, b.card_width * 4),
                max(1, b.card_height + 24),
            )
            use_settle = self.config.wait_for_settle and type(self.mouse) is MouseController
            before_roi = None
            if use_settle:
                try:
                    before_roi = capture_rect(roi)
                except Exception:
                    before_roi = None
            sx, sy = reconstruction.card_screen_center("stock", 0)
            self.mouse.click(sx, sy)
            if use_settle:
                wait_until_rect_settled(
                    roi,
                    before_img=before_roi,
                    initial_wait=0.22,
                    max_wait=self.config.stock_settle_max_seconds,
                    poll_interval=self.config.settle_poll_interval_seconds,
                    diff_threshold=self.config.settle_diff_threshold,
                )
            else:
                time.sleep(self.config.stock_click_wait_seconds)
            return ExecutionOutcome(issued=True, reason="clicked_stock", start_pos=(sx, sy))

        if move.kind in ("tableau_to_foundation", "waste_to_foundation"):
            sx, sy = reconstruction.card_screen_center(
                move.source_pile, move.source_index, move.card_index
            )
            dx, dy = reconstruction.card_screen_center("foundation", move.dest_index)
            use_settle = self.config.wait_for_settle and type(self.mouse) is MouseController
            b = reconstruction.board
            fb = b.foundation_boxes[move.dest_index]
            roi = Rect(
                max(0, reconstruction.origin_x + fb.x - 10),
                max(0, reconstruction.origin_y + fb.y - 10),
                max(1, fb.w + 20),
                max(1, fb.h + 20),
            )
            before_roi = capture_rect(roi) if use_settle else None
            self.mouse.drag(sx, sy, dx, dy)
            if use_settle:
                wait_until_rect_settled(
                    roi,
                    before_img=before_roi,
                    initial_wait=0.10,
                    max_wait=self.config.drag_settle_max_seconds,
                    poll_interval=self.config.settle_poll_interval_seconds,
                    diff_threshold=self.config.settle_diff_threshold,
                )
            else:
                time.sleep(self.config.animation_wait_seconds)
            return ExecutionOutcome(issued=True, reason="dragged_to_foundation", start_pos=(sx, sy), end_pos=(dx, dy))

        if move.kind in ("tableau_to_tableau", "waste_to_tableau", "foundation_to_tableau"):
            sx, sy = reconstruction.card_screen_center(
                move.source_pile, move.source_index, move.card_index
            )
            dx, dy = reconstruction.card_screen_center("tableau", move.dest_index)
            use_settle = self.config.wait_for_settle and type(self.mouse) is MouseController
            b = reconstruction.board
            tc = b.tableau_columns[move.dest_index]
            roi = Rect(
                max(0, reconstruction.origin_x + tc.x - 10),
                max(0, reconstruction.origin_y + max(0, dy - b.card_height // 2) - 10),
                max(1, tc.w + 20),
                max(1, int(b.card_height * 1.4)),
            )
            before_roi = capture_rect(roi) if use_settle else None
            self.mouse.drag(sx, sy, dx, dy)
            if use_settle:
                wait_until_rect_settled(
                    roi,
                    before_img=before_roi,
                    initial_wait=0.10,
                    max_wait=self.config.drag_settle_max_seconds,
                    poll_interval=self.config.settle_poll_interval_seconds,
                    diff_threshold=self.config.settle_diff_threshold,
                )
            else:
                time.sleep(self.config.animation_wait_seconds)
            return ExecutionOutcome(issued=True, reason="dragged_to_tableau", start_pos=(sx, sy), end_pos=(dx, dy))

        return ExecutionOutcome(issued=False, reason=f"Unsupported move kind: {move.kind}")
