"""Canonical state hashing for duplicate-state elimination in search."""

from __future__ import annotations

from engine.game_state import GameState


def canonical_state_key(state: GameState) -> tuple:
    """Produces a canonical, hashable representation of `state`.

    Normalizes equivalent permutations of:
    - The 7 tableau columns (sorted canonically so column swaps don't duplicate states)
    - The 4 foundation piles (sorted canonically by suit/top rank)

    Preserves everything affecting future legality:
    - Stock order and visibility
    - Waste order and visibility
    - Exact card identities, ordering, and face-up flags in each tableau column
    - Draw mode
    - Stock pass count (when waste/stock can still cycle differently)
    """
    stock_key = tuple((c.card_id, c.face_up) for c in state.stock)
    waste_key = tuple((c.card_id, c.face_up) for c in state.waste)

    tab_keys = tuple(
        sorted(tuple((c.card_id, c.face_up) for c in col) for col in state.tableau)
    )
    found_keys = tuple(
        sorted((f[0].suit, len(f)) if f else (-1, 0) for f in state.foundations)
    )

    return (
        state.draw_mode,
        state.stock_passes if state.scoring_mode == "vegas" else 0,
        found_keys,
        tab_keys,
        stock_key,
        waste_key,
    )


def state_hash(state: GameState) -> int:
    """Returns an integer hash for the canonical game state."""
    return hash(canonical_state_key(state))
