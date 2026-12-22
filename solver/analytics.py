"""Real-time game state data analysis and revelation tracking.

Especially valuable early in a game as cards change positions and new cards
are revealed from face-down tableau stacks or the stock pile.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from engine.card import (
    ALL_CARD_IDS,
    CLUBS,
    DIAMONDS,
    HEARTS,
    RANK_SHORT,
    SPADES,
    SUIT_SYMBOLS,
    Card,
    card_from_id,
)
from engine.game_state import GameState, Move
from engine.move_generator import generate_legal_moves
from solver.evaluator import evaluate_state, is_safe_to_foundation


@dataclass
class CardTransition:
    """Tracks a single card moving or becoming revealed between turns."""

    turn: int
    card_str: str
    event: str  # "revealed", "moved", "drawn", "to_foundation", "from_foundation"
    detail: str


@dataclass
class StateInsight:
    """Analytical snapshot of the current observable board and knowledge state."""

    turn: int
    known_count: int
    known_ratio: float
    unknown_count: int
    newly_revealed: list[str]
    unseen_by_suit: dict[int, int]
    unseen_red: int
    unseen_black: int
    unseen_aces: int
    unseen_kings: int
    next_needed_foundations: list[str]
    safe_foundation_moves: int
    revealing_moves: int
    mobility: int
    heuristic_score: float
    info_gain_estimate: float
    stagnation_turns: int
    recent_transitions: list[CardTransition] = field(default_factory=list)

    def unseen_suit_summary(self) -> str:
        return " ".join(
            f"{SUIT_SYMBOLS[s]}:{self.unseen_by_suit.get(s, 0)}"
            for s in (HEARTS, DIAMONDS, CLUBS, SPADES)
        )

    def summary(self) -> str:
        lines = [
            f"Turn {self.turn} | Knowledge: {self.known_count}/52 ({self.known_ratio * 100:.1f}%) | "
            f"Unseen: {self.unknown_count} (R:{self.unseen_red} B:{self.unseen_black})",
            f"  Unseen by suit: {self.unseen_suit_summary()} | Aces left: {self.unseen_aces} | Kings left: {self.unseen_kings}",
            f"  Mobility: {self.mobility} legal | Safe->Found: {self.safe_foundation_moves} | "
            f"Revealing moves: {self.revealing_moves} | InfoGain: {self.info_gain_estimate:.1f}",
            f"  Next foundation targets: {', '.join(self.next_needed_foundations) if self.next_needed_foundations else 'ALL COMPLETE'}",
        ]
        if self.newly_revealed:
            lines.append(f"  NEWLY REVEALED: {', '.join(self.newly_revealed)}")
        if self.stagnation_turns >= 4:
            lines.append(f"  ! Stagnation alert: {self.stagnation_turns} turns without new card revelation.")
        return "\n".join(lines)


class GameAnalytics:
    """Maintains longitudinal analytics across turns as cards move and reveal."""

    def __init__(self) -> None:
        self.turn: int = 0
        self.seen_card_ids: set[int] = set()
        self.knowledge_history: list[tuple[int, int]] = []  # (turn, known_count)
        self.transitions: list[CardTransition] = []
        self.stagnation_turns: int = 0
        self._last_state: GameState | None = None

    def reset(self) -> None:
        self.turn = 0
        self.seen_card_ids.clear()
        self.knowledge_history.clear()
        self.transitions.clear()
        self.stagnation_turns = 0
        self._last_state = None

    def _card_positions(self, state: GameState) -> dict[int, str]:
        pos: dict[int, str] = {}
        for i, c in enumerate(state.stock):
            if not c.is_unknown and c.face_up:
                pos[c.card_id] = f"Stock[{i}]"
        if state.waste:
            wc = state.waste[-1]
            if not wc.is_unknown and wc.face_up:
                pos[wc.card_id] = "Waste"
        for fi, f in enumerate(state.foundations):
            for c in f:
                if not c.is_unknown:
                    pos[c.card_id] = f"F{fi + 1}"
        for ti, col in enumerate(state.tableau):
            for c in col:
                if not c.is_unknown and c.face_up:
                    pos[c.card_id] = f"T{ti + 1}"
        return pos

    def _estimate_info_gain(self, state: GameState, moves: list[Move]) -> float:
        """Scores early-game information gain potential based on unseen cards and revealing options."""
        unknown_total = state.unknown_card_count
        if unknown_total == 0:
            return 0.0
        early_factor = min(1.0, unknown_total / 35.0)
        revealing = sum(1 for m in moves if m.reveals_hidden)
        draws = sum(1 for m in moves if m.kind == "draw_stock")
        score = revealing * 35.0 * (0.6 + 0.4 * early_factor)
        if draws > 0 and state.stock:
            # Probability that drawing reveals a brand-new card not yet seen
            score += 18.0 * early_factor
        return score

    def record(self, state: GameState, move_taken: Move | None = None) -> StateInsight:
        """Updates longitudinal analytics with a newly observed GameState."""
        self.turn += 1
        current_known = state.known_card_ids
        newly_ids = sorted(current_known - self.seen_card_ids)
        newly_cards = [card_from_id(cid, face_up=True) for cid in newly_ids]
        newly_labels = [c.short_str() for c in newly_cards]

        if newly_ids:
            self.stagnation_turns = 0
            for c in newly_cards:
                self.transitions.append(
                    CardTransition(
                        turn=self.turn,
                        card_str=c.short_str(),
                        event="revealed",
                        detail="Newly identified card on board",
                    )
                )
        elif self.turn > 1:
            self.stagnation_turns += 1

        # Track position changes for already-known cards
        if self._last_state is not None:
            prev_pos = self._card_positions(self._last_state)
            curr_pos = self._card_positions(state)
            for cid, new_loc in curr_pos.items():
                old_loc = prev_pos.get(cid)
                if old_loc is not None and old_loc != new_loc:
                    c = card_from_id(cid, face_up=True)
                    ev = "to_foundation" if new_loc.startswith("F") else "moved"
                    if old_loc.startswith("F") and not new_loc.startswith("F"):
                        ev = "from_foundation"
                    self.transitions.append(
                        CardTransition(
                            turn=self.turn,
                            card_str=c.short_str(),
                            event=ev,
                            detail=f"{old_loc} -> {new_loc}",
                        )
                    )
        elif move_taken is not None:
            self.transitions.append(
                CardTransition(
                    turn=self.turn,
                    card_str=move_taken.card.short_str() if move_taken.card else "--",
                    event="moved",
                    detail=move_taken.describe(),
                )
            )

        self.seen_card_ids.update(current_known)
        self.knowledge_history.append((self.turn, len(self.seen_card_ids)))
        self._last_state = state

        # Keep transition log bounded
        if len(self.transitions) > 200:
            self.transitions = self.transitions[-200:]

        # Constraint propagation over remaining unseen card pool
        unseen_ids = ALL_CARD_IDS - self.seen_card_ids
        suit_counts = Counter(cid // 13 for cid in unseen_ids)
        unseen_by_suit = {s: suit_counts.get(s, 0) for s in (HEARTS, DIAMONDS, CLUBS, SPADES)}
        unseen_red = unseen_by_suit[HEARTS] + unseen_by_suit[DIAMONDS]
        unseen_black = unseen_by_suit[CLUBS] + unseen_by_suit[SPADES]
        unseen_aces = sum(1 for cid in unseen_ids if (cid % 13) + 1 == 1)
        unseen_kings = sum(1 for cid in unseen_ids if (cid % 13) + 1 == 13)

        next_targets: list[str] = []
        for s in (HEARTS, DIAMONDS, CLUBS, SPADES):
            top = state.foundation_top_rank(s)
            if top < 13:
                nxt_rank = top + 1
                tag = "(seen)" if (s * 13 + nxt_rank - 1) in self.seen_card_ids else "(unseen)"
                next_targets.append(f"{RANK_SHORT[nxt_rank]}{SUIT_SYMBOLS[s]} {tag}")

        legal = generate_legal_moves(state)
        safe_found = sum(
            1
            for m in legal
            if m.kind in ("tableau_to_foundation", "waste_to_foundation")
            and m.card is not None
            and is_safe_to_foundation(m.card, state)
        )
        revealing_moves = sum(1 for m in legal if m.reveals_hidden)
        info_gain = self._estimate_info_gain(state, legal)

        return StateInsight(
            turn=self.turn,
            known_count=len(self.seen_card_ids),
            known_ratio=len(self.seen_card_ids) / 52.0,
            unknown_count=len(unseen_ids),
            newly_revealed=newly_labels,
            unseen_by_suit=unseen_by_suit,
            unseen_red=unseen_red,
            unseen_black=unseen_black,
            unseen_aces=unseen_aces,
            unseen_kings=unseen_kings,
            next_needed_foundations=next_targets,
            safe_foundation_moves=safe_found,
            revealing_moves=revealing_moves,
            mobility=len(legal),
            heuristic_score=evaluate_state(state),
            info_gain_estimate=info_gain,
            stagnation_turns=self.stagnation_turns,
            recent_transitions=list(self.transitions[-12:]),
        )
