"""Legal move generator for Klondike Solitaire."""

from __future__ import annotations

from engine.game_state import GameState, Move
from engine.rules import can_move_to_foundation, can_stack_on_tableau, is_valid_tableau_sequence


def generate_legal_moves(
    state: GameState,
    allow_foundation_rollback: bool = True,
    prune_pointless: bool = True,
) -> list[Move]:
    """Generates legal moves from `state`.

    When `prune_pointless` is True, removes strictly redundant moves such as:
    - Moving a King with no face-down cards underneath to another empty column.
    - Moving an Ace to a non-first empty foundation when an earlier foundation is empty.
    """
    moves: list[Move] = []

    first_empty_foundation = -1
    for i, f in enumerate(state.foundations):
        if not f:
            first_empty_foundation = i
            break

    first_empty_tableau = -1
    for i, col in enumerate(state.tableau):
        if not col:
            first_empty_tableau = i
            break

    # 1. Tableau -> Foundation
    for i, col in enumerate(state.tableau):
        if not col:
            continue
        card = col[-1]
        if card.is_unknown or not card.face_up:
            continue
        reveals = len(col) >= 2 and not col[-2].face_up
        for fi, f in enumerate(state.foundations):
            if not f and prune_pointless and fi != first_empty_foundation:
                continue
            if can_move_to_foundation(card, f):
                moves.append(
                    Move(
                        kind="tableau_to_foundation",
                        source_pile="tableau",
                        source_index=i,
                        dest_pile="foundation",
                        dest_index=fi,
                        card_index=len(col) - 1,
                        num_cards=1,
                        reveals_hidden=reveals,
                        card=card,
                    )
                )

    # 2. Waste -> Foundation
    if state.waste:
        wcard = state.waste[-1]
        if not wcard.is_unknown and wcard.face_up:
            for fi, f in enumerate(state.foundations):
                if not f and prune_pointless and fi != first_empty_foundation:
                    continue
                if can_move_to_foundation(wcard, f):
                    moves.append(
                        Move(
                            kind="waste_to_foundation",
                            source_pile="waste",
                            source_index=0,
                            dest_pile="foundation",
                            dest_index=fi,
                            card_index=len(state.waste) - 1,
                            num_cards=1,
                            reveals_hidden=False,
                            card=wcard,
                        )
                    )

    # 3. Tableau -> Tableau
    for src_i, src in enumerate(state.tableau):
        if not src:
            continue
        # Find the lowest index of a face-up known card that forms a valid tail sequence.
        first_face_up = -1
        for k in range(len(src) - 1, -1, -1):
            c = src[k]
            if c.is_unknown or not c.face_up:
                break
            first_face_up = k
        if first_face_up == -1:
            continue

        for card_idx in range(first_face_up, len(src)):
            seq = src[card_idx:]
            if not is_valid_tableau_sequence(seq):
                continue
            moving = seq[0]
            reveals = card_idx > 0 and not src[card_idx - 1].face_up
            is_king_at_base = moving.rank == 13 and card_idx == 0

            for dst_i, dst in enumerate(state.tableau):
                if src_i == dst_i:
                    continue
                target = dst[-1] if dst else None
                if target is None:
                    if moving.rank != 13:
                        continue
                    if prune_pointless and (is_king_at_base or dst_i != first_empty_tableau):
                        continue
                if not can_stack_on_tableau(moving, target):
                    continue

                # Avoid pointless partial splits when the whole sequence isn't being moved
                # unless moving the single top card to match something, actually in Klondike
                # moving a sub-sequence can be useful to uncover a card for foundation!
                moves.append(
                    Move(
                        kind="tableau_to_tableau",
                        source_pile="tableau",
                        source_index=src_i,
                        dest_pile="tableau",
                        dest_index=dst_i,
                        card_index=card_idx,
                        num_cards=len(seq),
                        reveals_hidden=reveals,
                        card=moving,
                    )
                )

    # 4. Waste -> Tableau
    if state.waste:
        wcard = state.waste[-1]
        if not wcard.is_unknown and wcard.face_up:
            for dst_i, dst in enumerate(state.tableau):
                target = dst[-1] if dst else None
                if target is None and prune_pointless and dst_i != first_empty_tableau:
                    continue
                if can_stack_on_tableau(wcard, target):
                    moves.append(
                        Move(
                            kind="waste_to_tableau",
                            source_pile="waste",
                            source_index=0,
                            dest_pile="tableau",
                            dest_index=dst_i,
                            card_index=len(state.waste) - 1,
                            num_cards=1,
                            reveals_hidden=False,
                            card=wcard,
                        )
                    )

    # 5. Foundation -> Tableau (for strategic flexibility)
    if allow_foundation_rollback:
        for fi, f in enumerate(state.foundations):
            if not f:
                continue
            fcard = f[-1]
            # Never pull back Aces or 2s; they are always strictly safe in foundation.
            if fcard.rank <= 2:
                continue
            for dst_i, dst in enumerate(state.tableau):
                target = dst[-1] if dst else None
                if target is None and prune_pointless and dst_i != first_empty_tableau:
                    continue
                if can_stack_on_tableau(fcard, target):
                    moves.append(
                        Move(
                            kind="foundation_to_tableau",
                            source_pile="foundation",
                            source_index=fi,
                            dest_pile="tableau",
                            dest_index=dst_i,
                            card_index=len(f) - 1,
                            num_cards=1,
                            reveals_hidden=False,
                            card=fcard,
                        )
                    )

    # 6. Stock draw / recycle
    if state.stock:
        moves.append(
            Move(
                kind="draw_stock",
                source_pile="stock",
                source_index=0,
                dest_pile="waste",
                dest_index=0,
                num_cards=min(state.draw_mode, len(state.stock)),
            )
        )
    elif state.waste:
        moves.append(
            Move(
                kind="recycle_stock",
                source_pile="waste",
                source_index=0,
                dest_pile="stock",
                dest_index=0,
                num_cards=len(state.waste),
            )
        )

    return moves
