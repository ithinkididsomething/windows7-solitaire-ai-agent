"""Expert strategic evaluation and ranked candidate system for Klondike Solitaire.

Separates legality (engine/fast_state.py) from strategic quality (this module).
All feature weights are configurable for offline tuning and benchmarking.
"""

from __future__ import annotations

from dataclasses import dataclass

from engine.fast_state import (
    CARD_COLOUR,
    CARD_RANK,
    CARD_SUIT,
    MV_DRAW,
    MV_F2T,
    MV_RECYCLE,
    MV_T2F,
    MV_T2T,
    MV_W2F,
    MV_W2T,
    FastMove,
    FastState,
    code_is_face_up,
    code_is_known_up,
    fast_move_to_move,
    generate_fast_moves,
)


@dataclass
class StrategyWeights:
    """Configurable weights for composite strategic scoring."""

    foundation_progress: float = 120.0
    safe_foundation_bonus: float = 35.0
    hidden_card_penalty: float = 145.0
    hidden_depth_quad_penalty: float = 5.5
    empty_column_value: float = 55.0
    empty_with_king_bonus: float = 42.0
    sequence_mobility: float = 6.5
    accessible_needed_card: float = 22.0
    accessible_ace_bonus: float = 45.0
    waste_accessibility: float = 18.0
    stock_pass_penalty: float = 16.0
    blocked_king_penalty: float = 14.0
    info_gain_reveal: float = 28.0
    risk_unsafe_foundation: float = 18.0


def is_safe_foundation_fast(card_id: int, foundations: tuple[int, int, int, int]) -> bool:
    """Returns True when advancing `card_id` to its foundation cannot hurt tableau play."""
    rank = CARD_RANK[card_id]
    if rank <= 2:
        return True
    if CARD_COLOUR[card_id] == 0:
        min_opp = min(foundations[2], foundations[3])
    else:
        min_opp = min(foundations[0], foundations[1])
    return min_opp >= rank - 1


def evaluate_fast_features(
    state: FastState,
    weights: StrategyWeights | None = None,
) -> tuple[float, dict[str, float]]:
    """Computes composite strategic score and individual measurable feature terms."""
    w = weights or StrategyWeights()
    if state.is_won:
        return 100000.0, {"foundation_progress": 100000.0}

    found = state.foundations
    f_count = found[0] + found[1] + found[2] + found[3]
    f_val = f_count * w.foundation_progress

    hidden_total = 0
    hidden_quad = 0.0
    empty_cols = 0
    accessible_kings = 0
    blocked_kings = 0
    run_len_total = 0
    needed_bonus = 0.0

    for col in state.tableau:
        if not col:
            empty_cols += 1
            continue

        top = col[-1]
        if code_is_known_up(top):
            ts = CARD_SUIT[top]
            tr = CARD_RANK[top]
            if tr == found[ts] + 1:
                needed_bonus += w.accessible_needed_card
                if tr == 1:
                    needed_bonus += w.accessible_ace_bonus

        clen = len(col)
        h_in_col = 0
        fu_start = clen
        for idx in range(clen - 1, -1, -1):
            c = col[idx]
            if not code_is_face_up(c):
                h_in_col += 1
                break
            fu_start = idx
        # Count any remaining hidden cards deeper in column
        for idx in range(fu_start - 1, -1, -1):
            if not code_is_face_up(col[idx]):
                h_in_col += 1

        hidden_total += h_in_col
        if h_in_col > 0:
            hidden_quad += h_in_col * h_in_col * w.hidden_depth_quad_penalty

        if fu_start < clen:
            run_len_total += clen - fu_start
            bcode = col[fu_start]
            if code_is_known_up(bcode) and CARD_RANK[bcode] == 13:
                if fu_start > 0:
                    accessible_kings += 1
                else:
                    needed_bonus += 18.0
        for idx in range(clen - 1):
            c = col[idx]
            if code_is_known_up(c) and CARD_RANK[c] == 13 and idx > 0:
                blocked_kings += 1

    hidden_val = -(hidden_total * w.hidden_card_penalty + hidden_quad)
    empty_val = empty_cols * w.empty_column_value
    if empty_cols > 0 and accessible_kings > 0:
        empty_val += min(empty_cols, accessible_kings) * w.empty_with_king_bonus
    mobility_val = run_len_total * w.sequence_mobility + needed_bonus

    waste_val = 0.0
    if state.waste:
        wc = state.waste[-1]
        if code_is_known_up(wc):
            ws = CARD_SUIT[wc]
            wr = CARD_RANK[wc]
            if wr == found[ws] + 1:
                waste_val += w.waste_accessibility
            if wr == 13 and empty_cols > 0:
                waste_val += 25.0

    risk = blocked_kings * w.blocked_king_penalty + state.stock_passes * w.stock_pass_penalty

    total = f_val + hidden_val + empty_val + mobility_val + waste_val - risk
    features = {
        "foundation_progress": round(f_val, 2),
        "hidden_card_value": round(hidden_val, 2),
        "empty_column_value": round(empty_val, 2),
        "sequence_mobility": round(mobility_val, 2),
        "waste_accessibility": round(waste_val, 2),
        "strategic_risk": round(risk, 2),
    }
    return total, features


def evaluate_fast_state(state: FastState, weights: StrategyWeights | None = None) -> float:
    score, _ = evaluate_fast_features(state, weights)
    return score


def immediate_move_score(
    state: FastState,
    move: FastMove,
    weights: StrategyWeights | None = None,
) -> tuple[float, str, float]:
    """Scores an immediate move and returns (score, reason, risk_penalty)."""
    w = weights or StrategyWeights()
    k = move.kind
    cid = move.card_id

    if k == MV_T2F:
        safe = cid >= 0 and is_safe_foundation_fast(cid, state.foundations)
        rank = CARD_RANK[cid] if cid >= 0 else 0
        # Delaying unsafe higher-rank promotions preserves crucial tableau landing spots.
        base = 128.0 if (safe or rank <= 2) else 72.0
        risk = 0.0 if (safe or rank <= 2) else w.risk_unsafe_foundation
        if move.reveals_hidden:
            hidden_in_src = sum(1 for c in state.tableau[move.src] if not code_is_face_up(c))
            return base + w.info_gain_reveal + 65.0 + hidden_in_src * 10.0, "Advances foundation and reveals hidden card", risk
        reason = "Safe foundation advancement" if (safe or rank <= 2) else "Unsafe foundation advance (may block tableau)"
        return base - risk, reason, risk

    if k == MV_W2F:
        safe = cid >= 0 and is_safe_foundation_fast(cid, state.foundations)
        rank = CARD_RANK[cid] if cid >= 0 else 0
        # Prefer revealing hidden tableau cards before pulling new cards from Waste.
        base = 112.0 if (safe or rank <= 2) else 60.0
        risk = 0.0 if (safe or rank <= 2) else w.risk_unsafe_foundation
        reason = "Safe waste-to-foundation advance" if (safe or rank <= 2) else "Unsafe waste-to-foundation (check tableau need)"
        return base - risk, reason, risk

    if k == MV_T2T:
        src = state.tableau[move.src]
        dst = state.tableau[move.dst]
        dst_empty = len(dst) == 0
        if move.reveals_hidden:
            hidden_in_src = sum(1 for c in src if not code_is_face_up(c))
            return 172.0 + hidden_in_src * 12.0, "Reveals hidden card (deep stack priority)", 0.0
        if dst_empty and cid >= 0 and CARD_RANK[cid] == 13:
            if move.card_idx > 0:
                from decision_engine.strategic_evaluator import evaluate_king_choice
                k_bonus = evaluate_king_choice(state, cid) * 0.45
                return 96.0 + k_bonus, "Moves King sequence to open column to free cards underneath", 0.0
            return -55.0, "Redundant King transfer between empty columns", 45.0
        if move.card_idx == 0:
            has_waiting_king = any(
                (col and code_is_known_up(col[i]) and CARD_RANK[col[i]] == 13 and i > 0)
                for col in state.tableau
                for i in range(len(col))
            ) or (bool(state.waste) and code_is_known_up(state.waste[-1]) and CARD_RANK[state.waste[-1]] == 13)
            return (98.0 if has_waiting_king else 62.0), (
                "Creates useful empty column for waiting King" if has_waiting_king else "Creates empty tableau column"
            ), 0.0

        # Evaluate "waiting / setup" value: does moving this card/run unlock Waste,
        # unblock a foundation card, or build a longer alternating row?
        bonus = 0.0
        reasons: list[str] = []
        exposed = src[move.card_idx - 1] if move.card_idx > 0 else -1
        if exposed >= 0 and code_is_known_up(exposed):
            ex_suit = CARD_SUIT[exposed]
            ex_rank = CARD_RANK[exposed]
            ex_col = CARD_COLOUR[exposed]
            # Unblocks a foundation advance on the next move
            if ex_rank == state.foundations[ex_suit] + 1:
                bonus += 65.0
                reasons.append("unblocks foundation card")
            # Directly creates a landing spot for the currently exposed Waste card
            if state.waste:
                wc = state.waste[-1]
                if code_is_known_up(wc) and CARD_RANK[wc] + 1 == ex_rank and CARD_COLOUR[wc] != ex_col:
                    bonus += 58.0
                    reasons.append("opens landing spot to pull waste card")
        # Reward building longer alternating rows ONLY when the move actually unlocks something.
        if not reasons:
            # Pure sideways shuffle between equivalent parents (e.g. 10C from JH to JD):
            # accomplishes nothing and causes infinite tableau ping-pong loops!
            return -18.0, "Pointless sideways tableau shuffle (exposes nothing useful)", 25.0

        new_row_len = len(dst) + move.num_cards
        if new_row_len >= 3:
            bonus += min(20.0, new_row_len * 3.0)

        reason = "Setup move: " + ", ".join(reasons)
        return 48.0 + bonus, reason, 0.0

    if k == MV_W2T:
        dst_empty = len(state.tableau[move.dst]) == 0
        has_hidden = state.hidden_tableau_count > 0
        if dst_empty and cid >= 0 and CARD_RANK[cid] == 13:
            return (62.0 if has_hidden else 95.0), "Places King from waste into empty column", 0.0
        # Bringing new cards from Waste onto the tableau is valuable when no reveal move
        # is available, but must NOT crowd the board ahead of revealing hidden cards.
        base_w2t = 52.0 if has_hidden else 88.0
        # Bonus if this waste card directly enables uncovering a hidden card (opposite-color
        # target on top of a hidden column so a tableau card can land on it next).
        dst_col = state.tableau[move.dst]
        if has_hidden and dst_col and any(not code_is_face_up(c) for c in dst_col):
            base_w2t += 14.0
        return base_w2t, "Moves waste card into tableau (secondary to revealing hidden cards)", 0.0

    if k == MV_DRAW:
        return 5.0, "Draws from stock (no stronger playable board move)", 12.0

    if k == MV_RECYCLE:
        risk = min(60.0, 20.0 + state.stock_passes * 8.0)
        return -5.0, "Recycles waste back into stock", risk

    if k == MV_F2T:
        return -25.0, "Pulls card back from foundation for tableau flexibility", 20.0

    return 0.0, "Legal move", 0.0


@dataclass
class RankedCandidate:
    """Single ranked move option matching the Decision Engine output specification."""

    rank: int
    move: FastMove
    move_str: str
    score: float
    immediate_score: float
    lookahead_score: float
    risk_penalty: float
    confidence: float
    reason: str

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "move": self.move_str,
            "score": round(self.score, 2),
            "immediate_score": round(self.immediate_score, 2),
            "lookahead_score": round(self.lookahead_score, 2),
            "risk_penalty": round(self.risk_penalty, 2),
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
        }


def compute_confidence(state: FastState, lookahead_depth: int, states_searched: int) -> float:
    """Computes an honest reliability score based on information completeness and search depth."""
    info_ratio = state.known_count / 52.0
    depth_factor = min(1.0, lookahead_depth / 8.0)
    search_factor = min(1.0, states_searched / 500.0)
    # Cap confidence when hidden/unknown cards remain
    cap = 0.99 if not state.has_unknown_cards else (0.55 + 0.40 * info_ratio)
    raw = 0.35 + 0.30 * info_ratio + 0.20 * depth_factor + 0.15 * search_factor
    return max(0.05, min(cap, raw))
