"""Move prioritisation heuristics for Klondike Solitaire search."""

from __future__ import annotations

from engine.game_state import GameState, Move
from solver.evaluator import is_safe_to_foundation


def score_move(state: GameState, move: Move) -> float:
    """Assigns a priority score to a legal move (higher = explore earlier)."""
    kind = move.kind
    card = move.card

    if kind == "tableau_to_foundation":
        if card is not None and is_safe_to_foundation(card, state):
            return 130.0 + (30.0 if move.reveals_hidden else 0.0)
        return 95.0 + (45.0 if move.reveals_hidden else 0.0)

    if kind == "waste_to_foundation":
        if card is not None and is_safe_to_foundation(card, state):
            return 125.0
        return 85.0

    if kind == "tableau_to_tableau":
        src = state.tableau[move.source_index]
        dst = state.tableau[move.dest_index]
        base = 20.0
        if move.reveals_hidden:
            # Prefer uncovering columns with more hidden cards
            hidden_count = sum(1 for c in src if not c.face_up)
            base += 100.0 + hidden_count * 5.0
        elif not dst and card is not None and card.rank == 13:
            # Moving King sequence to empty column only helpful if it frees cards
            base += 55.0 if move.card_index > 0 else -40.0
        elif move.card_index == 0 and not move.reveals_hidden:
            # Emptying a column can be useful if a King is waiting
            base += 30.0
        else:
            # Partial move to uncover something useful? Slightly lower priority.
            base += 10.0
        return base

    if kind == "waste_to_tableau":
        dst = state.tableau[move.dest_index]
        if not dst and card is not None and card.rank == 13:
            return 60.0
        return 50.0

    if kind == "draw_stock":
        return 15.0

    if kind == "recycle_stock":
        return 5.0

    if kind == "foundation_to_tableau":
        return -15.0

    return 0.0


def prioritize_moves(state: GameState, moves: list[Move]) -> list[Move]:
    """Returns `moves` sorted from highest priority to lowest."""
    return sorted(moves, key=lambda m: score_move(state, m), reverse=True)
