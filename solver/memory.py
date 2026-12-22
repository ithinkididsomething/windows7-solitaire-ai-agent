"""Persistent session memory and draw-loop / cycle detection for live Solitaire play."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from config.settings import BASE_DIR
from engine.card import Card

DEFAULT_MEMORY_PATH = BASE_DIR / "data" / "session_memory.jsonl"


@dataclass
class SessionMemory:
    """Tracks seen waste cards, visited board hashes, and consecutive no-progress draws."""

    log_path: Path = DEFAULT_MEMORY_PATH
    max_no_progress_draws: int = 28
    max_state_repeats: int = 2

    seen_waste_order: list[int] = field(default_factory=list)
    seen_waste_set: set[int] = field(default_factory=set)
    visited_states: Counter[str] = field(default_factory=Counter)
    consecutive_draws: int = 0
    draws_since_progress: int = 0
    waste_cycles_detected: int = 0
    total_decisions: int = 0

    def reset(self) -> None:
        self.seen_waste_order.clear()
        self.seen_waste_set.clear()
        self.visited_states.clear()
        self.consecutive_draws = 0
        self.draws_since_progress = 0
        self.waste_cycles_detected = 0
        self.total_decisions = 0

    def record_state(self, state_id: str, waste_top: Card | None = None) -> int:
        """Records a visited Zobrist state hash and returns its visit count."""
        self.visited_states[state_id] += 1
        if waste_top is not None and not waste_top.is_unknown and waste_top.face_up:
            cid = waste_top.card_id
            if cid in self.seen_waste_set and (not self.seen_waste_order or self.seen_waste_order[-1] != cid):
                self.waste_cycles_detected += 1
            if not self.seen_waste_order or self.seen_waste_order[-1] != cid:
                self.seen_waste_order.append(cid)
            self.seen_waste_set.add(cid)
        return self.visited_states[state_id]

    def record_move(
        self,
        state_id: str,
        move_kind: str,
        move_desc: str,
        decision_ms: float,
        search_states: int,
        confidence: float,
    ) -> None:
        """Updates draw/progress counters and persists the decision record to disk."""
        self.total_decisions += 1
        if move_kind in ("draw_stock", "recycle_stock"):
            self.consecutive_draws += 1
            self.draws_since_progress += 1
        else:
            self.consecutive_draws = 0
            # Non-draw progress resets seen waste cycle tracking
            self.draws_since_progress = 0
            self.waste_cycles_detected = 0
            self.seen_waste_order.clear()
            self.seen_waste_set.clear()

        self._persist(
            {
                "ts": round(time.time(), 3),
                "state_id": state_id,
                "move_kind": move_kind,
                "move": move_desc,
                "decision_ms": round(decision_ms, 2),
                "search_states": search_states,
                "confidence": round(confidence, 3),
                "consecutive_draws": self.consecutive_draws,
            }
        )

    def should_stop_for_loop(self, state_id: str) -> str | None:
        """Stops the instant an exact board state repeats after a stock pass with zero progress.

        Allows a full first pass (every new waste card has a unique state_id),
        then stops immediately on the first exact repeat instead of looping forever.
        """
        if self.draws_since_progress >= self.max_no_progress_draws:
            return f"Reached {self.draws_since_progress} consecutive stock draws with no playable progress."
        if self.visited_states.get(state_id, 0) >= self.max_state_repeats and self.draws_since_progress >= 5:
            return f"Full stock pass completed with zero progress (exact state {state_id[:8]} repeated)."
        if self.waste_cycles_detected >= 2 and self.draws_since_progress >= 10:
            return f"Stock/waste cycle detected ({self.waste_cycles_detected} repeats) with no progress."
        return None

    def _persist(self, record: dict) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except Exception:
            pass
