"""Unit tests for legal move generation."""

from engine.card import CLUBS, DIAMONDS, HEARTS, SPADES, Card
from engine.game_state import GameState
from engine.move_generator import generate_legal_moves
from engine.rules import is_valid_move


def test_generate_legal_moves_all_valid():
    state = GameState.deal_random(seed=7, draw_mode=1)
    moves = generate_legal_moves(state)
    assert len(moves) >= 1
    for m in moves:
        assert is_valid_move(state, m)


def test_reveals_hidden_flag_and_sequence_move():
    state = GameState(
        tableau=(
            (Card(CLUBS, 5, face_up=False), Card(HEARTS, 8, face_up=True), Card(SPADES, 7, face_up=True)),
            (Card(SPADES, 9, face_up=True),),
            (),
            (),
            (),
            (),
            (),
        )
    )
    moves = generate_legal_moves(state)
    seq_moves = [
        m for m in moves
        if m.kind == "tableau_to_tableau" and m.source_index == 0 and m.dest_index == 1 and m.num_cards == 2
    ]
    assert len(seq_moves) == 1
    assert seq_moves[0].reveals_hidden is True


def test_no_move_with_unknown_face_up_card():
    state = GameState(
        tableau=(
            (Card.unknown(face_up=True),),
            (Card(SPADES, 9, face_up=True),),
            (),
            (),
            (),
            (),
            (),
        ),
        waste=(Card.unknown(face_up=True),),
    )
    moves = generate_legal_moves(state)
    # Only recycle_stock is legal; no card-identity move may be generated from UNKNOWN cards.
    assert [m.kind for m in moves] == ["recycle_stock"]
