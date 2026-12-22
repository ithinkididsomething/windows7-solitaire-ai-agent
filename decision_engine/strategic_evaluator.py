"""Multistage Klondike strategic evaluation, foundation dependencies, and King parity.

Adapts heuristic weights across game stages (early/mid/endgame) inspired by
Bjarnason, Tadepalli & Fern (2007).
"""

from __future__ import annotations

from dataclasses import dataclass

from engine.fast_state import (
    CARD_COLOUR,
    CARD_RANK,
    CARD_SUIT,
    FastState,
    code_is_face_up,
    code_is_known_up,
)


def game_stage(state: FastState) -> str:
    """Classifies the current deal into 'early', 'mid', or 'endgame'."""
    hidden = state.hidden_tableau_count
    found = state.foundation_count
    if found >= 34 or hidden == 0:
        return "endgame"
    if hidden <= 10 or found >= 16:
        return "mid"
    return "early"


@dataclass
class FoundationDependency:
    """Dependency analysis for promoting a card to its foundation."""

    card_id: int
    safe: bool
    needed_by_tableau: bool
    blocking_low_cards: list[int]
    reason: str


def analyze_foundation_dependency(state: FastState, card_id: int) -> FoundationDependency:
    """Checks whether opposite-colour cards one rank lower still need this card as a landing spot."""
    rank = CARD_RANK[card_id]
    colour = CARD_COLOUR[card_id]
    opp_suits = (2, 3) if colour == 0 else (0, 1)

    if rank <= 2:
        return FoundationDependency(
            card_id=card_id,
            safe=True,
            needed_by_tableau=False,
            blocking_low_cards=[],
            reason="Aces and Twos are never needed as tableau landing cards.",
        )

    needed_rank = rank - 1
    opp_min_found = min(state.foundations[s] for s in opp_suits)
    if opp_min_found >= needed_rank:
        return FoundationDependency(
            card_id=card_id,
            safe=True,
            needed_by_tableau=False,
            blocking_low_cards=[],
            reason="Both opposite-colour lower ranks are already safely in foundations.",
        )

    blocking: list[int] = []
    for s in opp_suits:
        if state.foundations[s] < needed_rank:
            dep_cid = s * 13 + needed_rank - 1
            blocking.append(dep_cid)

    return FoundationDependency(
        card_id=card_id,
        safe=False,
        needed_by_tableau=True,
        blocking_low_cards=blocking,
        reason=f"May still be needed to support opposite-colour rank-{needed_rank} cards.",
    )


def evaluate_king_choice(state: FastState, king_cid: int) -> float:
    """Scores moving a specific King into an empty column using colour parity & Q/J support."""
    if CARD_RANK[king_cid] != 13:
        return 0.0
    k_col = CARD_COLOUR[king_cid]
    opp_col = 1 - k_col
    score = 0.0

    # Check accessible opposite-colour Queens and matching-colour Jacks
    has_opp_queen = False
    has_same_jack = False
    for pile in state.tableau:
        for code in pile:
            if not code_is_known_up(code):
                continue
            r = CARD_RANK[code]
            c = CARD_COLOUR[code]
            if r == 12 and c == opp_col:
                has_opp_queen = True
            elif r == 11 and c == k_col:
                has_same_jack = True

    if has_opp_queen:
        score += 35.0
    if has_opp_queen and has_same_jack:
        score += 25.0

    # Encourage colour parity among Kings already anchored at base of columns
    base_king_colours = [
        CARD_COLOUR[col[0]]
        for col in state.tableau
        if col and code_is_known_up(col[0]) and CARD_RANK[col[0]] == 13
    ]
    if base_king_colours and opp_col in base_king_colours and k_col not in base_king_colours:
        score += 12.0
    return score


def multistage_evaluate(state: FastState) -> float:
    """Multistage heuristic evaluation tuned for early, mid, and endgame play."""
    if state.is_won:
        return 100000.0

    stage = game_stage(state)
    if stage == "early":
        w_found, w_hidden, w_empty, w_run, w_low = 95.0, 120.0, 62.0, 8.0, 48.0
    elif stage == "mid":
        w_found, w_hidden, w_empty, w_run, w_low = 125.0, 105.0, 55.0, 7.0, 35.0
    else:
        w_found, w_hidden, w_empty, w_run, w_low = 180.0, 90.0, 40.0, 4.0, 20.0

    score = state.foundation_count * w_found
    hidden = state.hidden_tableau_count
    score -= hidden * w_hidden

    empty_cols = 0
    for col in state.tableau:
        if not col:
            empty_cols += 1
            continue
        top = col[-1]
        if code_is_known_up(top):
            ts = CARD_SUIT[top]
            tr = CARD_RANK[top]
            if tr == state.foundations[ts] + 1:
                score += 22.0
            if tr <= 2:
                score += w_low * (1.2 if tr == 1 else 0.7)
        # Reward deeper face-up alternating runs and penalize buried hidden stacks
        h_cnt = 0
        fu_cnt = 0
        for code in col:
            if code_is_face_up(code):
                fu_cnt += 1
            else:
                h_cnt += 1
        score += fu_cnt * w_run
        score -= h_cnt * h_cnt * 3.0

        # King placement quality bonus when King anchors column
        if code_is_known_up(col[0]) and CARD_RANK[col[0]] == 13:
            score += evaluate_king_choice(state, col[0]) * 0.4

    score += empty_cols * w_empty
    score -= state.stock_passes * 15.0
    return score
