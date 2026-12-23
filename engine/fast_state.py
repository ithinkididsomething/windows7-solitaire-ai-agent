"""Compact integer & bitmask Klondike state representation with Zobrist hashing.

Designed for ultra-fast search with minimal object allocation:
- Card IDs: 0..51 (`suit * 13 + rank - 1`), `-1` for unknown.
- Visibility packed as a sign/flag integer:
    face-up known card:  cid (0..51)
    face-down known:     cid + 64
    face-up unknown:     UNKNOWN_UP   = 128
    face-down unknown:   UNKNOWN_DOWN = 129
- 52-bit `known_mask` integer tracks all known cards in O(1).
- Deterministic Zobrist 64-bit hash keys support instant transposition lookups.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from engine.card import Card, card_from_id
from engine.game_state import GameState, Move

# Compact encoded slot values
UNKNOWN_UP = 128
UNKNOWN_DOWN = 129
FACE_DOWN_OFFSET = 64
ALL_CARDS_MASK = (1 << 52) - 1

# Precomputed card property tables (indexed by cid 0..51)
CARD_SUIT: tuple[int, ...] = tuple(cid // 13 for cid in range(52))
CARD_RANK: tuple[int, ...] = tuple((cid % 13) + 1 for cid in range(52))
CARD_COLOUR: tuple[int, ...] = tuple(0 if (cid // 13) in (0, 1) else 1 for cid in range(52))
CARD_BIT: tuple[int, ...] = tuple(1 << cid for cid in range(52))


def encode_card(card: Card) -> int:
    if card.is_unknown:
        return UNKNOWN_UP if card.face_up else UNKNOWN_DOWN
    return card.card_id if card.face_up else card.card_id + FACE_DOWN_OFFSET


def decode_card(code: int) -> Card:
    if code == UNKNOWN_UP:
        return Card.unknown(face_up=True)
    if code == UNKNOWN_DOWN:
        return Card.unknown(face_up=False)
    if code >= FACE_DOWN_OFFSET:
        return card_from_id(code - FACE_DOWN_OFFSET, face_up=False)
    return card_from_id(code, face_up=True)


def code_cid(code: int) -> int:
    if code >= UNKNOWN_UP:
        return -1
    return code - FACE_DOWN_OFFSET if code >= FACE_DOWN_OFFSET else code


def code_is_face_up(code: int) -> bool:
    if code == UNKNOWN_UP:
        return True
    if code == UNKNOWN_DOWN:
        return False
    return code < FACE_DOWN_OFFSET


def code_is_known_up(code: int) -> bool:
    return 0 <= code < 52


def flip_up(code: int) -> int:
    if code == UNKNOWN_DOWN:
        return UNKNOWN_UP
    if FACE_DOWN_OFFSET <= code < UNKNOWN_UP:
        return code - FACE_DOWN_OFFSET
    return code


def flip_down(code: int) -> int:
    if code == UNKNOWN_UP:
        return UNKNOWN_DOWN
    if 0 <= code < 52:
        return code + FACE_DOWN_OFFSET
    return code


# Deterministic 64-bit Zobrist table for fast canonical hashing
_Z_RNG = random.Random(0x50117A12E)
_Z_STOCK = [[_Z_RNG.getrandbits(64) for _ in range(130)] for _ in range(52)]
_Z_WASTE = [[_Z_RNG.getrandbits(64) for _ in range(130)] for _ in range(52)]
_Z_TAB = [[[_Z_RNG.getrandbits(64) for _ in range(130)] for _ in range(25)] for _ in range(7)]
_Z_FOUND = [[_Z_RNG.getrandbits(64) for _ in range(14)] for _ in range(4)]
_Z_DRAW = {1: _Z_RNG.getrandbits(64), 3: _Z_RNG.getrandbits(64)}
_Z_PASS = [_Z_RNG.getrandbits(64) for _ in range(64)]


@dataclass(frozen=True, slots=True)
class FastMove:
    """Compact integer-encoded legal move."""

    kind: int  # 0=T->T, 1=W->T, 2=T->F, 3=W->F, 4=F->T, 5=DRAW, 6=RECYCLE
    src: int
    dst: int
    card_idx: int
    num_cards: int
    card_id: int  # -1 for draw/recycle
    reveals_hidden: bool


MV_T2T = 0
MV_W2T = 1
MV_T2F = 2
MV_W2F = 3
MV_F2T = 4
MV_DRAW = 5
MV_RECYCLE = 6


@dataclass(slots=True)
class FastState:
    """Compact Klondike state optimized for rapid copy-on-write search."""

    stock: tuple[int, ...]
    waste: tuple[int, ...]
    tableau: tuple[tuple[int, ...], ...]
    foundations: tuple[int, int, int, int]  # top rank per suit (0=Hearts..3=Spades)
    draw_mode: int
    stock_passes: int
    known_mask: int
    zhash: int

    @property
    def foundation_count(self) -> int:
        f = self.foundations
        return f[0] + f[1] + f[2] + f[3]

    @property
    def is_won(self) -> bool:
        f = self.foundations
        return f[0] == 13 and f[1] == 13 and f[2] == 13 and f[3] == 13

    @property
    def hidden_tableau_count(self) -> int:
        total = 0
        for col in self.tableau:
            for code in col:
                if not code_is_face_up(code):
                    total += 1
        return total

    @property
    def unknown_mask(self) -> int:
        return ALL_CARDS_MASK ^ self.known_mask

    @property
    def known_count(self) -> int:
        return self.known_mask.bit_count()

    @property
    def unknown_count(self) -> int:
        return 52 - self.known_mask.bit_count()

    @property
    def has_unknown_cards(self) -> bool:
        for c in self.stock:
            if c >= UNKNOWN_UP:
                return True
        for c in self.waste:
            if c >= UNKNOWN_UP:
                return True
        for col in self.tableau:
            for c in col:
                if c >= UNKNOWN_UP:
                    return True
        return False


def compute_zhash(
    stock: tuple[int, ...],
    waste: tuple[int, ...],
    tableau: tuple[tuple[int, ...], ...],
    foundations: tuple[int, int, int, int],
    draw_mode: int,
    stock_passes: int,
) -> int:
    h = _Z_DRAW.get(draw_mode, 0)
    h ^= _Z_PASS[min(63, stock_passes)]
    for s in range(4):
        h ^= _Z_FOUND[s][foundations[s]]
    for i, c in enumerate(stock):
        if i < 52:
            h ^= _Z_STOCK[i][c]
    for i, c in enumerate(waste):
        if i < 52:
            h ^= _Z_WASTE[i][c]
    # Canonicalize tableau column order via sorting keys so column swaps share hash.
    col_hashes = []
    for col in tableau:
        ch = 0
        for r, c in enumerate(col):
            if r < 25:
                ch ^= _Z_TAB[0][r][c]
        col_hashes.append(ch)
    col_hashes.sort()
    # Mix sorted column hashes with distinct prime multipliers for order-independence
    for idx, ch in enumerate(col_hashes):
        h ^= ((ch * (idx * 2654435761 + 1)) & 0xFFFFFFFFFFFFFFFF)
    return h


def from_game_state(state: GameState) -> FastState:
    """Converts a structured GameState into a compact FastState."""
    stock = tuple(encode_card(c) for c in state.stock)
    waste = tuple(encode_card(c) for c in state.waste)
    tableau = tuple(tuple(encode_card(c) for c in col) for col in state.tableau)

    found = [0, 0, 0, 0]
    known_mask = 0
    for f in state.foundations:
        if f and not f[-1].is_unknown:
            s = f[0].suit
            top_r = f[-1].rank
            found[s] = top_r
            for r in range(1, top_r + 1):
                known_mask |= CARD_BIT[s * 13 + r - 1]
    found_t = (found[0], found[1], found[2], found[3])

    for pile in (stock, waste, *tableau):
        for code in pile:
            cid = code_cid(code)
            if cid >= 0:
                known_mask |= CARD_BIT[cid]

    zh = compute_zhash(stock, waste, tableau, found_t, state.draw_mode, 0)
    return FastState(
        stock=stock,
        waste=waste,
        tableau=tableau,
        foundations=found_t,
        draw_mode=state.draw_mode,
        stock_passes=state.stock_passes,
        known_mask=known_mask,
        zhash=zh,
    )


def resolve_foundation_index(game_state: GameState | None, suit: int) -> int:
    """Maps a suit ID (0..3) to its actual pile index inside `game_state.foundations`.

    `FastState.foundations` is suit-indexed, whereas `GameState.foundations` stores
    piles in their physical on-screen order (left to right).
    """
    if game_state is None:
        return suit
    for i, f in enumerate(game_state.foundations):
        if f and not f[-1].is_unknown and f[0].suit == suit:
            return i
    for i, f in enumerate(game_state.foundations):
        if not f:
            return i
    return suit


def fast_move_to_move(
    state: FastState,
    fm: FastMove,
    game_state: GameState | None = None,
) -> Move:
    """Converts a FastMove back into a readable engine.game_state.Move."""
    card = card_from_id(fm.card_id, face_up=True) if fm.card_id >= 0 else None
    if fm.kind == MV_T2T:
        return Move("tableau_to_tableau", "tableau", fm.src, "tableau", fm.dst, fm.card_idx, fm.num_cards, fm.reveals_hidden, card)
    if fm.kind == MV_W2T:
        return Move("waste_to_tableau", "waste", 0, "tableau", fm.dst, fm.card_idx, 1, False, card)
    if fm.kind == MV_T2F:
        dst_i = resolve_foundation_index(game_state, fm.dst)
        return Move("tableau_to_foundation", "tableau", fm.src, "foundation", dst_i, fm.card_idx, 1, fm.reveals_hidden, card)
    if fm.kind == MV_W2F:
        dst_i = resolve_foundation_index(game_state, fm.dst)
        return Move("waste_to_foundation", "waste", 0, "foundation", dst_i, fm.card_idx, 1, False, card)
    if fm.kind == MV_F2T:
        src_i = resolve_foundation_index(game_state, fm.src)
        return Move("foundation_to_tableau", "foundation", src_i, "tableau", fm.dst, fm.card_idx, 1, False, card)
    if fm.kind == MV_DRAW:
        return Move("draw_stock", "stock", 0, "waste", 0, -1, fm.num_cards, False, None)
    return Move("recycle_stock", "waste", 0, "stock", 0, -1, fm.num_cards, False, None)


def generate_fast_moves(state: FastState, allow_foundation_rollback: bool = True) -> list[FastMove]:
    """Ultra-fast legal move generator over compact integer arrays."""
    moves: list[FastMove] = []
    tab = state.tableau
    found = state.foundations

    first_empty_tab = -1
    for i in range(7):
        if not tab[i]:
            first_empty_tab = i
            break

    # 1. Tableau -> Foundation
    for i in range(7):
        col = tab[i]
        if not col:
            continue
        code = col[-1]
        if not code_is_known_up(code):
            continue
        suit = CARD_SUIT[code]
        rank = CARD_RANK[code]
        if rank == found[suit] + 1:
            reveals = len(col) >= 2 and not code_is_face_up(col[-2])
            moves.append(FastMove(MV_T2F, i, suit, len(col) - 1, 1, code, reveals))

    # 2. Waste -> Foundation
    if state.waste:
        wcode = state.waste[-1]
        if code_is_known_up(wcode):
            suit = CARD_SUIT[wcode]
            rank = CARD_RANK[wcode]
            if rank == found[suit] + 1:
                moves.append(FastMove(MV_W2F, 0, suit, len(state.waste) - 1, 1, wcode, False))

    # 3. Tableau -> Tableau (single cards and valid alternating descending runs)
    for si in range(7):
        src = tab[si]
        if not src:
            continue
        slen = len(src)
        first_up = slen
        for k in range(slen - 1, -1, -1):
            if not code_is_known_up(src[k]):
                break
            first_up = k
        if first_up == slen:
            continue

        # Pre-check consecutive valid run starting points (bottom-to-top)
        for ci in range(first_up, slen):
            # Verify src[ci:] is a valid descending alternating sequence
            valid_seq = True
            for j in range(ci, slen - 1):
                cu = src[j]
                cl = src[j + 1]
                if CARD_RANK[cl] + 1 != CARD_RANK[cu] or CARD_COLOUR[cl] == CARD_COLOUR[cu]:
                    valid_seq = False
                    break
            if not valid_seq:
                continue

            mcode = src[ci]
            mrank = CARD_RANK[mcode]
            mcol = CARD_COLOUR[mcode]
            reveals = ci > 0 and not code_is_face_up(src[ci - 1])
            is_king_base = mrank == 13 and ci == 0

            for di in range(7):
                if si == di:
                    continue
                dst = tab[di]
                if not dst:
                    if mrank == 13 and not is_king_base and di == first_empty_tab:
                        moves.append(FastMove(MV_T2T, si, di, ci, slen - ci, mcode, reveals))
                else:
                    tcode = dst[-1]
                    if code_is_known_up(tcode) and mrank + 1 == CARD_RANK[tcode] and mcol != CARD_COLOUR[tcode]:
                        moves.append(FastMove(MV_T2T, si, di, ci, slen - ci, mcode, reveals))

    # 4. Waste -> Tableau
    if state.waste:
        wcode = state.waste[-1]
        if code_is_known_up(wcode):
            wrank = CARD_RANK[wcode]
            wcol = CARD_COLOUR[wcode]
            for di in range(7):
                dst = tab[di]
                if not dst:
                    if wrank == 13 and di == first_empty_tab:
                        moves.append(FastMove(MV_W2T, 0, di, len(state.waste) - 1, 1, wcode, False))
                else:
                    tcode = dst[-1]
                    if code_is_known_up(tcode) and wrank + 1 == CARD_RANK[tcode] and wcol != CARD_COLOUR[tcode]:
                        moves.append(FastMove(MV_W2T, 0, di, len(state.waste) - 1, 1, wcode, False))

    # 5. Foundation -> Tableau (skip Aces and 2s — always strictly safe in foundation)
    if allow_foundation_rollback:
        for suit in range(4):
            top_r = found[suit]
            if top_r <= 2:
                continue
            fcode = suit * 13 + top_r - 1
            fcol = CARD_COLOUR[fcode]
            for di in range(7):
                dst = tab[di]
                if not dst:
                    if top_r == 13 and di == first_empty_tab:
                        moves.append(FastMove(MV_F2T, suit, di, top_r - 1, 1, fcode, False))
                else:
                    tcode = dst[-1]
                    if code_is_known_up(tcode) and top_r + 1 == CARD_RANK[tcode] and fcol != CARD_COLOUR[tcode]:
                        moves.append(FastMove(MV_F2T, suit, di, top_r - 1, 1, fcode, False))

    # 6. Stock draw / recycle
    if state.stock:
        moves.append(FastMove(MV_DRAW, 0, 0, -1, min(state.draw_mode, len(state.stock)), -1, False))
    elif state.waste:
        moves.append(FastMove(MV_RECYCLE, 0, 0, -1, len(state.waste), -1, False))

    return moves


def apply_fast_move(state: FastState, move: FastMove) -> FastState:
    """Applies `move` incrementally without mutating `state`."""
    stock = state.stock
    waste = state.waste
    tab = list(state.tableau)
    found = list(state.foundations)
    passes = state.stock_passes

    k = move.kind
    if k == MV_DRAW:
        n = min(state.draw_mode, len(stock))
        drawn = stock[-n:]
        stock = stock[:-n]
        waste = waste + tuple(flip_up(c) for c in reversed(drawn))
    elif k == MV_RECYCLE:
        stock = tuple(flip_down(c) for c in reversed(waste))
        waste = ()
        passes += 1
    elif k == MV_T2T:
        src = tab[move.src]
        moving = src[move.card_idx :]
        rem = src[: move.card_idx]
        if rem and not code_is_face_up(rem[-1]):
            rem = rem[:-1] + (flip_up(rem[-1]),)
        tab[move.src] = rem
        tab[move.dst] = tab[move.dst] + moving
    elif k == MV_W2T:
        card = waste[-1]
        waste = waste[:-1]
        tab[move.dst] = tab[move.dst] + (card,)
    elif k == MV_T2F:
        src = tab[move.src]
        rem = src[:-1]
        if rem and not code_is_face_up(rem[-1]):
            rem = rem[:-1] + (flip_up(rem[-1]),)
        tab[move.src] = rem
        found[move.dst] += 1
    elif k == MV_W2F:
        waste = waste[:-1]
        found[move.dst] += 1
    elif k == MV_F2T:
        suit = move.src
        fcode = suit * 13 + found[suit] - 1
        found[suit] -= 1
        tab[move.dst] = tab[move.dst] + (fcode,)

    tab_t = (tab[0], tab[1], tab[2], tab[3], tab[4], tab[5], tab[6])
    found_t = (found[0], found[1], found[2], found[3])
    zh = compute_zhash(stock, waste, tab_t, found_t, state.draw_mode, 0)
    return FastState(
        stock=stock,
        waste=waste,
        tableau=tab_t,
        foundations=found_t,
        draw_mode=state.draw_mode,
        stock_passes=passes,
        known_mask=state.known_mask,
        zhash=zh,
    )
