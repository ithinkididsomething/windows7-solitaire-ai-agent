"""Stock and waste macro-action compression respecting Draw-1 and Draw-3 rules.

Compresses consecutive stock clicks into reachable playable opportunities without
making non-exposed cards playable or skipping meaningful intermediate decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

from engine.fast_state import (
    CARD_COLOUR,
    CARD_RANK,
    CARD_SUIT,
    MV_DRAW,
    MV_RECYCLE,
    FastMove,
    FastState,
    apply_fast_move,
    code_is_known_up,
)


@dataclass(frozen=True, slots=True)
class StockMacro:
    """A compressed sequence of stock draws/recycles ending at a playable waste card."""

    num_draws: int
    recycled: bool
    target_card_id: int
    playable_on: str  # "foundation" | "tableau" | "unknown_exposure"
    execution_moves: tuple[FastMove, ...]


def _is_card_playable(state: FastState, cid: int) -> str | None:
    suit = CARD_SUIT[cid]
    rank = CARD_RANK[cid]
    col = CARD_COLOUR[cid]
    if rank == state.foundations[suit] + 1:
        return "foundation"
    for pile in state.tableau:
        if not pile:
            if rank == 13:
                return "tableau"
        else:
            top = pile[-1]
            if code_is_known_up(top) and rank + 1 == CARD_RANK[top] and col != CARD_COLOUR[top]:
                return "tableau"
    return None


def compress_stock_opportunities(
    state: FastState,
    max_steps: int = 24,
    allow_recycle: bool = False,
) -> list[StockMacro]:
    """Enumerates reachable playable waste cards along the exact Draw-1 / Draw-3 stock order."""
    macros: list[StockMacro] = []
    sim = state
    moves_taken: list[FastMove] = []
    recycled = False

    for step in range(1, max_steps + 1):
        if sim.stock:
            mv = FastMove(MV_DRAW, 0, 0, -1, min(sim.draw_mode, len(sim.stock)), -1, False)
        elif allow_recycle and not recycled and sim.waste:
            mv = FastMove(MV_RECYCLE, 0, 0, -1, len(sim.waste), -1, False)
            recycled = True
        else:
            break

        sim = apply_fast_move(sim, mv)
        moves_taken.append(mv)
        if not sim.waste:
            continue

        top = sim.waste[-1]
        if not code_is_known_up(top):
            # Stop compressing at first unknown exposure so real observation occurs.
            macros.append(
                StockMacro(
                    num_draws=step,
                    recycled=recycled,
                    target_card_id=-1,
                    playable_on="unknown_exposure",
                    execution_moves=tuple(moves_taken),
                )
            )
            break

        play_type = _is_card_playable(sim, top)
        if play_type is not None:
            macros.append(
                StockMacro(
                    num_draws=step,
                    recycled=recycled,
                    target_card_id=top,
                    playable_on=play_type,
                    execution_moves=tuple(moves_taken),
                )
            )

    return macros
