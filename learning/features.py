"""Observable-only feature extraction for learned Value, Policy, and Pattern Memory.

STRICT ANTI-CLAIRVOYANCE GUARANTEE:
Every feature reads ONLY face-up known cards, foundation tops, pile sizes, and
game metadata. Unknown/face-down card identities are NEVER inspected.
"""

from __future__ import annotations

import numpy as np

from decision_engine.strategic_evaluator import (
    analyze_foundation_dependency,
    evaluate_king_choice,
    game_stage,
)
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
    generate_fast_moves,
)

STATE_FEATURE_DIM = 28
ACTION_FEATURE_DIM = 22

ACTION_TYPE_NAMES = {
    MV_T2T: "T2T",
    MV_W2T: "W2T",
    MV_T2F: "T2F",
    MV_W2F: "W2F",
    MV_F2T: "F2T",
    MV_DRAW: "DRAW",
    MV_RECYCLE: "RECYCLE",
}


def extract_state_features(state: FastState) -> np.ndarray:
    """Computes a bounded 28-dim float32 vector strictly from observable board state."""
    f = np.zeros(STATE_FEATURE_DIM, dtype=np.float32)
    found = state.foundations
    f_total = found[0] + found[1] + found[2] + found[3]
    stage = game_stage(state)

    f[0] = f_total / 52.0
    f[1] = min(found) / 13.0
    f[2] = max(found) / 13.0
    f[3] = (found[0] + found[1]) / 26.0  # red foundation progress
    f[4] = (found[2] + found[3]) / 26.0  # black foundation progress

    hidden_total = 0
    max_hidden_col = 0
    empty_cols = 0
    fu_total = 0
    max_run = 0
    base_kings = 0
    buried_kings = 0
    accessible_aces = 0
    accessible_twos = 0
    buried_low = 0
    top_to_found = 0
    safe_found_ready = 0
    king_qj_support = 0.0
    has_nonbase_king = False

    for col in state.tableau:
        if not col:
            empty_cols += 1
            continue
        clen = len(col)
        h_cnt = 0
        fu_cnt = 0
        for idx, code in enumerate(col):
            if code_is_face_up(code):
                fu_cnt += 1
                if code_is_known_up(code):
                    r = CARD_RANK[code]
                    if r == 13:
                        if idx == 0:
                            base_kings += 1
                        else:
                            buried_kings += 1
                            has_nonbase_king = True
                            king_qj_support = max(king_qj_support, evaluate_king_choice(state, code) / 72.0)
                    elif r <= 2 and idx < clen - 1:
                        buried_low += 1
            else:
                h_cnt += 1
        hidden_total += h_cnt
        if h_cnt > max_hidden_col:
            max_hidden_col = h_cnt
        fu_total += fu_cnt
        if fu_cnt > max_run:
            max_run = fu_cnt

        top = col[-1]
        if code_is_known_up(top):
            ts = CARD_SUIT[top]
            tr = CARD_RANK[top]
            if tr == 1:
                accessible_aces += 1
            elif tr == 2:
                accessible_twos += 1
            if tr == found[ts] + 1:
                top_to_found += 1
                if analyze_foundation_dependency(state, top).safe:
                    safe_found_ready += 1

    waste_playable_f = 0.0
    waste_playable_t = 0.0
    if state.waste:
        wc = state.waste[-1]
        if code_is_known_up(wc):
            ws = CARD_SUIT[wc]
            wr = CARD_RANK[wc]
            if wr == found[ws] + 1:
                waste_playable_f = 1.0
            if wr == 13:
                has_nonbase_king = True
                if empty_cols > 0:
                    waste_playable_t = 1.0
            else:
                wcol = CARD_COLOUR[wc]
                for col in state.tableau:
                    if col and code_is_known_up(col[-1]) and wr + 1 == CARD_RANK[col[-1]] and wcol != CARD_COLOUR[col[-1]]:
                        waste_playable_t = 1.0
                        break

    moves = generate_fast_moves(state, allow_foundation_rollback=False)
    n_legal = len(moves)
    n_reveals = sum(1 for m in moves if m.reveals_hidden)

    f[5] = hidden_total / 21.0
    f[6] = max_hidden_col / 6.0
    f[7] = empty_cols / 7.0
    f[8] = 1.0 if (empty_cols > 0 and has_nonbase_king) else 0.0
    f[9] = fu_total / 28.0
    f[10] = max_run / 13.0
    f[11] = base_kings / 4.0
    f[12] = buried_kings / 4.0
    f[13] = min(1.0, accessible_aces / 4.0)
    f[14] = min(1.0, accessible_twos / 4.0)
    f[15] = min(1.0, buried_low / 6.0)
    f[16] = min(1.0, top_to_found / 4.0)
    f[17] = min(1.0, safe_found_ready / 4.0)
    f[18] = min(1.0, king_qj_support)
    f[19] = len(state.stock) / 24.0
    f[20] = len(state.waste) / 24.0
    f[21] = waste_playable_f
    f[22] = waste_playable_t
    f[23] = min(1.0, state.stock_passes / 8.0)
    f[24] = 1.0 if state.draw_mode == 3 else 0.0
    f[25] = min(1.0, n_legal / 12.0)
    f[26] = min(1.0, n_reveals / 4.0)
    # Encoded game stage progression (early=0.0, mid=0.5, endgame=1.0)
    f[27] = 0.0 if stage == "early" else 0.5 if stage == "mid" else 1.0
    return f


def extract_action_features(state: FastState, move: FastMove) -> np.ndarray:
    """Computes a bounded 22-dim float32 feature vector for candidate `(state, move)`."""
    a = np.zeros(ACTION_FEATURE_DIM, dtype=np.float32)
    k = move.kind
    if 0 <= k <= 6:
        a[k] = 1.0  # one-hot move kind (0..6)

    cid = move.card_id
    stage = game_stage(state)
    stage_num = 0.0 if stage == "early" else 0.5 if stage == "mid" else 1.0

    a[7] = 1.0 if move.reveals_hidden else 0.0
    if k in (MV_T2T, MV_T2F) and 0 <= move.src < 7:
        src = state.tableau[move.src]
        src_hidden = sum(1 for c in src if not code_is_face_up(c))
        a[8] = src_hidden / 6.0
        if move.card_idx == 0:
            a[9] = 1.0  # empties source column
            # Does freeing this column actually help a waiting King?
            has_waiting_king = any(
                (col and code_is_known_up(col[i]) and CARD_RANK[col[i]] == 13 and i > 0)
                for col in state.tableau
                for i in range(len(col))
            ) or (bool(state.waste) and code_is_known_up(state.waste[-1]) and CARD_RANK[state.waste[-1]] == 13)
            a[10] = 1.0 if has_waiting_king else 0.0

        # Check whether moving exposes a foundation-ready card or landing spot for Waste
        if move.card_idx > 0:
            exposed = src[move.card_idx - 1]
            if code_is_known_up(exposed):
                ex_s, ex_r, ex_c = CARD_SUIT[exposed], CARD_RANK[exposed], CARD_COLOUR[exposed]
                if ex_r == state.foundations[ex_s] + 1:
                    a[11] = 1.0
                if state.waste and code_is_known_up(state.waste[-1]):
                    wc = state.waste[-1]
                    if CARD_RANK[wc] + 1 == ex_r and CARD_COLOUR[wc] != ex_c:
                        a[12] = 1.0

    if cid >= 0:
        rank = CARD_RANK[cid]
        a[13] = rank / 13.0
        a[14] = 1.0 if rank <= 2 else 0.0
        if k in (MV_T2F, MV_W2F):
            dep = analyze_foundation_dependency(state, cid)
            a[15] = 1.0 if dep.safe else 0.0
            a[16] = 1.0 if dep.needed_by_tableau else 0.0
        if rank == 13 and k in (MV_T2T, MV_W2T, MV_F2T) and 0 <= move.dst < 7 and not state.tableau[move.dst]:
            a[17] = evaluate_king_choice(state, cid) / 72.0
            a[18] = 1.0 if move.num_cards > 1 else 0.0

    a[19] = min(1.0, move.num_cards / 10.0)
    a[20] = 1.0 if (k == MV_T2T and not move.reveals_hidden and move.card_idx > 0 and a[11] == 0.0 and a[12] == 0.0) else 0.0
    a[21] = (1.0 - stage_num) * a[7]  # early-game reveal synergy
    return a


def pattern_signature(state: FastState, move: FastMove) -> str:
    """Compact strategic pattern key for SQLite `strategic_patterns` aggregation."""
    stage = game_stage(state)
    k = move.kind
    parts = [stage, f"d{state.draw_mode}"]
    if k in (MV_T2F, MV_W2F) and move.card_id >= 0:
        dep = analyze_foundation_dependency(state, move.card_id)
        r_bin = "low" if CARD_RANK[move.card_id] <= 2 else "mid" if CARD_RANK[move.card_id] <= 7 else "high"
        parts.append(f"f_{r_bin}_{'safe' if dep.safe else 'dep'}")
    elif k == MV_T2T:
        if move.reveals_hidden:
            h_src = sum(1 for c in state.tableau[move.src] if not code_is_face_up(c))
            parts.append("rev_deep" if h_src >= 4 else "rev_shallow")
        elif move.card_id >= 0 and CARD_RANK[move.card_id] == 13 and not state.tableau[move.dst]:
            kc = evaluate_king_choice(state, move.card_id)
            parts.append("king_qj" if kc >= 35.0 else "king_solo")
        elif move.card_idx == 0:
            parts.append("clear_col")
        else:
            parts.append("rearrange")
    elif k == MV_W2T:
        parts.append("waste_king" if (move.card_id >= 0 and CARD_RANK[move.card_id] == 13) else "waste_play")
    elif k == MV_DRAW:
        parts.append("draw")
    elif k == MV_RECYCLE:
        parts.append("recycle")
    elif k == MV_F2T:
        parts.append("rollback")
    return "|".join(parts)
