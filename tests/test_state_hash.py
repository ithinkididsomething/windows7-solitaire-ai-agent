"""Unit tests for canonical state hashing."""

from engine.card import CLUBS, HEARTS, SPADES, Card
from engine.game_state import GameState
from engine.state_hash import canonical_state_key, state_hash


def test_tableau_column_permutation_invariant():
    col_a = (Card(HEARTS, 8, True),)
    col_b = (Card(SPADES, 9, True),)
    s1 = GameState(tableau=(col_a, col_b, (), (), (), (), ()))
    s2 = GameState(tableau=(col_b, (), col_a, (), (), (), ()))
    assert canonical_state_key(s1) == canonical_state_key(s2)
    assert state_hash(s1) == state_hash(s2)


def test_stock_order_distinguished():
    s1 = GameState(stock=(Card(HEARTS, 1, False), Card(CLUBS, 2, False)))
    s2 = GameState(stock=(Card(CLUBS, 2, False), Card(HEARTS, 1, False)))
    assert canonical_state_key(s1) != canonical_state_key(s2)


def test_draw_mode_distinguished():
    s1 = GameState(draw_mode=1)
    s2 = GameState(draw_mode=3)
    assert canonical_state_key(s1) != canonical_state_key(s2)
