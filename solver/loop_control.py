"""Loop detection, reversal evaluation, execution watchdog, and state versioning."""

from __future__ import annotations

import hashlib
import time
from collections import Counter, deque
from dataclasses import dataclass, field

from engine.fast_state import MV_F2T, MV_T2F, MV_T2T, MV_W2F, MV_W2T, FastMove, FastState


@dataclass
class ProgressSnapshot:
    """Measures meaningful strategic progress after each completed move."""

    foundation_count: int
    hidden_count: int
    empty_cols: int
    known_count: int
    legal_moves: int

    def is_better_than(self, prev: "ProgressSnapshot | None") -> bool:
        if prev is None:
            return True
        if self.foundation_count > prev.foundation_count:
            return True
        if self.hidden_count < prev.hidden_count:
            return True
        if self.known_count > prev.known_count:
            return True
        if self.empty_cols > prev.empty_cols:
            return True
        return False


def is_immediate_reversal(prev: FastMove | None, curr: FastMove) -> bool:
    """Detects moves that directly undo the immediately preceding move."""
    if prev is None:
        return False
    # Tableau ping-pong: T1 -> T2 followed by T2 -> T1 of the same card/run
    if prev.kind == MV_T2T and curr.kind == MV_T2T:
        return prev.src == curr.dst and prev.dst == curr.src and prev.card_id == curr.card_id
    # Foundation ping-pong: F -> T followed by T -> F of the same card
    if prev.kind == MV_F2T and curr.kind == MV_T2F:
        return prev.card_id == curr.card_id and prev.dst == curr.src
    if prev.kind == MV_T2F and curr.kind == MV_F2T:
        return prev.card_id == curr.card_id and prev.src == curr.dst
    return False


def is_strategically_justified_reversal(
    curr: FastMove,
    resulting_state: FastState,
    prev_state: FastState,
) -> bool:
    """Allows a reversal when it yields genuine new information or improved accessibility."""
    if curr.reveals_hidden:
        return True
    if resulting_state.hidden_tableau_count < prev_state.hidden_tableau_count:
        return True
    if resulting_state.foundation_count > prev_state.foundation_count and curr.kind in (MV_T2F, MV_W2F):
        return True
    # Creating a new empty column can unlock a blocked King
    prev_empty = sum(1 for col in prev_state.tableau if not col)
    curr_empty = sum(1 for col in resulting_state.tableau if not col)
    if curr_empty > prev_empty:
        return True
    return False


@dataclass
class ExecutionWatchdog:
    """Prevents endless retries of failed mouse actions using bounded backoff."""

    max_retries_per_action: int = 3
    base_backoff_s: float = 0.08
    _failures: Counter[tuple[str, str]] = field(default_factory=Counter)
    total_retries: int = 0

    def record_failure(self, state_id: str, action_sig: str) -> tuple[bool, float]:
        """Records a failed action. Returns (should_retry, backoff_seconds)."""
        key = (state_id, action_sig)
        self._failures[key] += 1
        count = self._failures[key]
        if count >= self.max_retries_per_action:
            return False, 0.0
        self.total_retries += 1
        backoff = self.base_backoff_s * (2 ** (count - 1))
        return True, min(1.0, backoff)

    def record_success(self, state_id: str, action_sig: str) -> None:
        self._failures.pop((state_id, action_sig), None)

    def reset(self) -> None:
        self._failures.clear()
        self.total_retries = 0


@dataclass
class StateVersionGuard:
    """Monotonic version counter ensuring stale search results cannot execute."""

    version: int = 0

    def bump(self) -> int:
        self.version += 1
        return self.version

    def is_fresh(self, captured_version: int) -> bool:
        return captured_version == self.version


@dataclass
class GroupedLogger:
    """Groups repeated warning messages to prevent log flooding."""

    counts: Counter[str] = field(default_factory=Counter)
    max_emit_per_key: int = 3

    def should_emit(self, key: str) -> tuple[bool, int]:
        self.counts[key] += 1
        c = self.counts[key]
        if c <= self.max_emit_per_key or c % 10 == 0:
            return True, c
        return False, c

    def reset(self) -> None:
        self.counts.clear()


@dataclass
class LoopController:
    """Centralized cycle detector, progress monitor, and warning grouper."""

    max_no_progress_moves: int = 24
    history_limit: int = 64

    visited_hashes: set[int] = field(default_factory=set)
    recent_moves: deque[FastMove] = field(default_factory=lambda: deque(maxlen=64))
    stock_waste_configs: set[tuple] = field(default_factory=set)
    last_progress: ProgressSnapshot | None = None
    no_progress_moves: int = 0
    repeated_states_detected: int = 0
    reversals_blocked: int = 0
    stock_cycles_detected: int = 0
    warnings: GroupedLogger = field(default_factory=GroupedLogger)
    watchdog: ExecutionWatchdog = field(default_factory=ExecutionWatchdog)
    version_guard: StateVersionGuard = field(default_factory=StateVersionGuard)

    def reset(self) -> None:
        self.visited_hashes.clear()
        self.recent_moves.clear()
        self.stock_waste_configs.clear()
        self.last_progress = None
        self.no_progress_moves = 0
        self.repeated_states_detected = 0
        self.reversals_blocked = 0
        self.stock_cycles_detected = 0
        self.warnings.reset()
        self.watchdog.reset()
        self.version_guard.bump()

    def observe_state(self, state: FastState, legal_move_count: int) -> bool:
        """Records `state` and returns True if it was already visited before."""
        is_repeat = state.zhash in self.visited_hashes
        if is_repeat:
            self.repeated_states_detected += 1
        else:
            self.visited_hashes.add(state.zhash)

        sw_key = (state.draw_mode, state.stock, state.waste)
        if sw_key in self.stock_waste_configs:
            self.stock_cycles_detected += 1
        else:
            self.stock_waste_configs.add(sw_key)

        snap = ProgressSnapshot(
            foundation_count=state.foundation_count,
            hidden_count=state.hidden_tableau_count,
            empty_cols=sum(1 for col in state.tableau if not col),
            known_count=state.known_count,
            legal_moves=legal_move_count,
        )
        if self.last_progress is None:
            self.no_progress_moves = 0
        elif snap.is_better_than(self.last_progress):
            self.no_progress_moves = 0
            # New meaningful progress clears stale stock/waste cycle memory
            self.stock_waste_configs.clear()
        else:
            self.no_progress_moves += 1
        self.last_progress = snap
        return is_repeat

    def should_penalize_move(
        self,
        prev_state: FastState,
        move: FastMove,
        resulting_state: FastState,
    ) -> tuple[bool, str]:
        """Returns (should_penalize, reason) for pointless reversals or repeated states."""
        prev_move = self.recent_moves[-1] if self.recent_moves else None
        if is_immediate_reversal(prev_move, move):
            if not is_strategically_justified_reversal(move, resulting_state, prev_state):
                self.reversals_blocked += 1
                return True, "Pointless immediate reversal"
        if resulting_state.zhash in self.visited_hashes and not resulting_state.is_won:
            if not is_strategically_justified_reversal(move, resulting_state, prev_state):
                return True, "Leads to previously visited board configuration"
        return False, ""

    def record_move(self, move: FastMove) -> None:
        self.recent_moves.append(move)

    def is_similar_to_recent(self, move: FastMove, window: int = 10) -> tuple[bool, str]:
        """Checks if `move` repeats or resembles recent moves (same card bounce, pile ping-pong, or draw loop)."""
        recent = list(self.recent_moves)[-window:]
        if not recent:
            return False, ""

        last = recent[-1]
        # 1. Exact duplicate of the immediately preceding move
        if (
            move.kind == last.kind
            and move.src == last.src
            and move.dst == last.dst
            and move.card_id == last.card_id
            and move.kind not in (5, 6)
        ):
            return True, "Exact repeat of last move"

        # 2. Immediate reversal of the preceding move
        if is_immediate_reversal(last, move):
            return True, "Immediate reversal of last move"

        # 3. Same card bouncing between 2 or more piles repeatedly
        if move.card_id >= 0 and move.kind not in (5, 6):
            card_window = 12 if (move.kind == MV_T2T and not move.reveals_hidden) else 4
            card_moves = [m for m in recent[-card_window:] if m.card_id == move.card_id and m.kind not in (5, 6)]
            if len(card_moves) >= 2:
                return True, f"Same card (id={move.card_id}) moved repeatedly between piles"

        # 4. Same pile-pair bouncing back and forth
        if move.kind in (MV_T2T, MV_F2T, MV_T2F):
            pair = {move.src, move.dst}
            pair_window = 10 if (move.kind == MV_T2T and not move.reveals_hidden) else 4
            pair_hits = sum(
                1 for m in recent[-pair_window:]
                if m.kind in (MV_T2T, MV_F2T, MV_T2F) and {m.src, m.dst} == pair
            )
            if pair_hits >= 2:
                return True, "Repeated back-and-forth between the same two piles"

        # 5. Repeatedly drawing/recycling stock cards on a loop (allow full Draw-3 pass first)
        if move.kind in (5, 6):
            tail_draws = sum(1 for m in recent[-8:] if m.kind in (5, 6))
            if tail_draws >= 8:
                return True, "Repeated stock drawing loop"

        return False, ""

    def select_loop_breaking_move(
        self,
        ranked_moves: list,
        window: int = 6,
    ):
        """Returns the highest-ranked candidate that does NOT repeat/resemble recent moves.

        Walks optimal (#1) -> lower -> lower -> lowest. Returns None only if every
        available move is similar to the recent loop.
        """
        for cand in ranked_moves:
            similar, _ = self.is_similar_to_recent(cand.move, window=window)
            if not similar:
                return cand
        return None

    def has_stalled(self) -> bool:
        return self.no_progress_moves >= self.max_no_progress_moves


def image_digest(arr) -> str:
    """Fast SHA-1 fingerprint of a downsampled card crop for recognition loop prevention."""
    h = hashlib.sha1()
    h.update(arr.tobytes())
    return h.hexdigest()[:16]
