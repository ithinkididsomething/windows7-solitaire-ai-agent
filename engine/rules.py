"""Klondike Solitaire rule engine.

Independently validates and applies every move before execution.
"""

from __future__ import annotations

from engine.card import Card
from engine.game_state import GameState, Move


def can_stack_on_tableau(moving: Card, target: Card | None) -> bool:
    """Checks if `moving` can legally be placed on top of `target` in a tableau column."""
    if moving.is_unknown or not moving.face_up:
        return False
    if target is None:
        return moving.rank == 13  # Only Kings can enter empty columns
    if target.is_unknown or not target.face_up:
        return False
    return moving.rank + 1 == target.rank and moving.colour != target.colour


def can_move_to_foundation(card: Card, foundation: tuple[Card, ...]) -> bool:
    """Checks if `card` can legally be placed on top of `foundation`."""
    if card.is_unknown or not card.face_up:
        return False
    if not foundation:
        return card.rank == 1  # Empty foundation accepts only an Ace
    top = foundation[-1]
    if top.is_unknown:
        return False
    return card.suit == top.suit and card.rank == top.rank + 1


def is_valid_tableau_sequence(cards: tuple[Card, ...]) -> bool:
    """Checks whether a slice of cards forms a legal movable face-up sequence."""
    if not cards:
        return False
    for c in cards:
        if c.is_unknown or not c.face_up:
            return False
    for i in range(len(cards) - 1):
        upper = cards[i]
        lower = cards[i + 1]
        if lower.rank + 1 != upper.rank or lower.colour == upper.colour:
            return False
    return True


def is_valid_move(state: GameState, move: Move) -> bool:
    """Validates that `move` is completely legal in `state`."""
    kind = move.kind

    if kind == "draw_stock":
        return len(state.stock) > 0 and move.num_cards == min(state.draw_mode, len(state.stock))

    if kind == "recycle_stock":
        return len(state.stock) == 0 and len(state.waste) > 0

    if kind == "tableau_to_tableau":
        src_i, dst_i = move.source_index, move.dest_index
        if not (0 <= src_i < 7 and 0 <= dst_i < 7 and src_i != dst_i):
            return False
        src = state.tableau[src_i]
        if not (0 <= move.card_index < len(src)):
            return False
        seq = src[move.card_index :]
        if len(seq) != move.num_cards or not is_valid_tableau_sequence(seq):
            return False
        target = state.tableau[dst_i][-1] if state.tableau[dst_i] else None
        return can_stack_on_tableau(seq[0], target)

    if kind == "waste_to_tableau":
        if not state.waste or not (0 <= move.dest_index < 7):
            return False
        card = state.waste[-1]
        target = state.tableau[move.dest_index][-1] if state.tableau[move.dest_index] else None
        return can_stack_on_tableau(card, target)

    if kind == "tableau_to_foundation":
        src_i, dst_i = move.source_index, move.dest_index
        if not (0 <= src_i < 7 and 0 <= dst_i < 4):
            return False
        src = state.tableau[src_i]
        if not src:
            return False
        return can_move_to_foundation(src[-1], state.foundations[dst_i])

    if kind == "waste_to_foundation":
        dst_i = move.dest_index
        if not state.waste or not (0 <= dst_i < 4):
            return False
        return can_move_to_foundation(state.waste[-1], state.foundations[dst_i])

    if kind == "foundation_to_tableau":
        src_i, dst_i = move.source_index, move.dest_index
        if not (0 <= src_i < 4 and 0 <= dst_i < 7):
            return False
        f = state.foundations[src_i]
        if not f:
            return False
        target = state.tableau[dst_i][-1] if state.tableau[dst_i] else None
        return can_stack_on_tableau(f[-1], target)

    return False


def apply_move(state: GameState, move: Move, validate: bool = False) -> GameState:
    """Applies `move` to `state` and returns a new GameState.

    When a face-down card is exposed, it remains unknown if its identity is unknown,
    or is flipped face-up if its identity is already known (e.g. in simulations).
    """
    if validate and not is_valid_move(state, move):
        raise ValueError(f"Illegal move: {move} on state:\n{state.summary()}")

    stock = state.stock
    waste = state.waste
    tableau = list(state.tableau)
    foundations = list(state.foundations)
    stock_passes = state.stock_passes
    score = state.score

    kind = move.kind

    if kind == "draw_stock":
        n = min(state.draw_mode, len(stock))
        drawn = stock[-n:]
        # In Klondike, the top card of stock goes to bottom of the drawn batch
        # (flipped in order so the last drawn card sits on top of waste).
        flipped = tuple(c.flip(True) for c in reversed(drawn))
        stock = stock[:-n]
        waste = waste + flipped

    elif kind == "recycle_stock":
        # Waste bottom becomes stock top so order is preserved across passes.
        stock = tuple(c.flip(False) for c in reversed(waste))
        waste = ()
        stock_passes += 1
        if score is not None and state.scoring_mode == "standard":
            if state.draw_mode == 1:
                score = max(0, score - 100)
            elif state.draw_mode == 3 and stock_passes >= 4:
                score = max(0, score - 20)

    elif kind == "tableau_to_tableau":
        src = tableau[move.source_index]
        dst = tableau[move.dest_index]
        moving = src[move.card_index :]
        remaining = src[: move.card_index]
        if remaining and not remaining[-1].face_up:
            remaining = remaining[:-1] + (remaining[-1].flip(True),)
            if score is not None and state.scoring_mode == "standard":
                score += 5
        tableau[move.source_index] = remaining
        tableau[move.dest_index] = dst + moving

    elif kind == "waste_to_tableau":
        card = waste[-1]
        waste = waste[:-1]
        tableau[move.dest_index] = tableau[move.dest_index] + (card,)
        if score is not None and state.scoring_mode == "standard":
            score += 5

    elif kind == "tableau_to_foundation":
        src = tableau[move.source_index]
        card = src[-1]
        remaining = src[:-1]
        if remaining and not remaining[-1].face_up:
            remaining = remaining[:-1] + (remaining[-1].flip(True),)
            if score is not None and state.scoring_mode == "standard":
                score += 5
        tableau[move.source_index] = remaining
        foundations[move.dest_index] = foundations[move.dest_index] + (card,)
        if score is not None and state.scoring_mode == "standard":
            score += 10

    elif kind == "waste_to_foundation":
        card = waste[-1]
        waste = waste[:-1]
        foundations[move.dest_index] = foundations[move.dest_index] + (card,)
        if score is not None and state.scoring_mode == "standard":
            score += 10

    elif kind == "foundation_to_tableau":
        f = foundations[move.source_index]
        card = f[-1]
        foundations[move.source_index] = f[:-1]
        tableau[move.dest_index] = tableau[move.dest_index] + (card,)
        if score is not None and state.scoring_mode == "standard":
            score = max(0, score - 15)

    return GameState(
        stock=stock,
        waste=waste,
        tableau=tuple(tableau),
        foundations=tuple(foundations),
        draw_mode=state.draw_mode,
        stock_passes=stock_passes,
        score=score,
        scoring_mode=state.scoring_mode,
        moves_played=state.moves_played + 1,
    )
