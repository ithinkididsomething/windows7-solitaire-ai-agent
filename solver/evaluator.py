"""Strategic state evaluation and constraint propagation for Klondike Solitaire."""

from __future__ import annotations

from engine.card import ALL_CARD_IDS, CLUBS, DIAMONDS, HEARTS, SPADES, Card
from engine.game_state import GameState


def is_safe_to_foundation(card: Card, state: GameState) -> bool:
    """Determines if moving `card` to its foundation is strategically safe.

    A card is guaranteed safe when:
    - It is an Ace (1) or a 2 (never needed to hold a lower card on tableau).
    - Both opposite-colour foundations have reached at least `card.rank - 1`
      (or `card.rank - 2` if the same-colour other suit is also >= `card.rank - 1`).
    """
    if card.is_unknown or not card.face_up:
        return False
    if card.rank <= 2:
        return True

    if card.is_red:
        opp_suits = (CLUBS, SPADES)
    else:
        opp_suits = (HEARTS, DIAMONDS)

    min_opp = min(state.foundation_top_rank(s) for s in opp_suits)
    return min_opp >= card.rank - 1


def possible_hidden_identities(state: GameState) -> frozenset[int]:
    """Constraint propagation: returns card IDs not currently known anywhere on the board."""
    return ALL_CARD_IDS - state.known_card_ids


def evaluate_state(state: GameState) -> float:
    """Evaluates a GameState heuristically; higher is better.

    Features rewarded:
    - Foundation progress (especially safe advances)
    - Fewer face-down (hidden) tableau cards
    - More face-up organized tableau sequences
    - Useful empty tableau columns (especially when a King is accessible)
    - Accessibility of Aces and next-needed foundation cards
    - Fewer cards trapped behind unknown cards

    Features penalized:
    - High count of hidden tableau cards
    - Excessive stock recycles without progress
    - Blocked Kings with no empty columns
    """
    if state.is_won:
        return 100000.0

    score = 0.0

    # 1. Foundation progress (strong positive signal)
    f_count = state.foundation_count
    score += f_count * 120.0

    # 2. Hidden tableau cards (huge penalty - revealing cards is critical)
    hidden = state.hidden_tableau_count
    score -= hidden * 95.0

    # 3. Empty tableau columns & accessible Kings
    empty_cols = 0
    accessible_kings = 0
    face_up_runs = 0
    blocked_kings = 0

    needed_ranks = {
        s: state.foundation_top_rank(s) + 1 for s in (HEARTS, DIAMONDS, CLUBS, SPADES)
    }

    for col in state.tableau:
        if not col:
            empty_cols += 1
            continue

        top = col[-1]
        if not top.is_unknown and top.face_up:
            # Reward accessible next-needed foundation cards
            if top.rank == needed_ranks[top.suit]:
                score += 22.0
            # Reward accessible Aces
            if top.rank == 1:
                score += 45.0

        # Inspect visible tail
        face_up_start = len(col)
        for idx in range(len(col) - 1, -1, -1):
            c = col[idx]
            if c.is_unknown or not c.face_up:
                break
            face_up_start = idx

        if face_up_start < len(col):
            bottom_up = col[face_up_start]
            run_len = len(col) - face_up_start
            face_up_runs += run_len
            if bottom_up.rank == 13:
                if face_up_start > 0:
                    accessible_kings += 1
                else:
                    # King already anchoring an empty column
                    score += 18.0
        # Penalize Kings buried under face-up cards
        for idx, c in enumerate(col[:-1]):
            if not c.is_unknown and c.face_up and c.rank == 13 and idx > 0:
                blocked_kings += 1

        # Extra penalty for deep stacks of hidden cards
        hidden_in_col = sum(1 for c in col if not c.face_up)
        if hidden_in_col > 0:
            score -= hidden_in_col * hidden_in_col * 3.5

    score += empty_cols * 55.0
    if empty_cols > 0 and accessible_kings > 0:
        score += min(empty_cols, accessible_kings) * 40.0
    score += face_up_runs * 6.0
    score -= blocked_kings * 12.0

    # 4. Waste accessibility
    if state.waste:
        wtop = state.waste[-1]
        if not wtop.is_unknown and wtop.face_up:
            if wtop.rank == needed_ranks[wtop.suit]:
                score += 18.0
            if wtop.rank == 13 and empty_cols > 0:
                score += 25.0

    # 5. Penalize excessive stock passes without clearing hidden cards
    score -= state.stock_passes * 15.0

    # 6. Penalize leaving many unknown cards in stock+waste if hidden tableau is clear
    if hidden == 0:
        score -= (len(state.stock) + len(state.waste)) * 4.0

    return score


def heuristic_cost_to_go(state: GameState) -> float:
    """Admissible-inspired distance estimate to winning (lower is closer to win)."""
    if state.is_won:
        return 0.0
    cards_left = 52 - state.foundation_count
    hidden = state.hidden_tableau_count
    # Each hidden card needs at least 1 move to expose + 1 move to foundation.
    return float(cards_left + hidden * 1.6)
