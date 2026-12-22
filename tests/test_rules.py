"""Unit tests for Klondike Solitaire card model and rule engine."""

import pytest

from engine.card import CLUBS, DIAMONDS, HEARTS, SPADES, Card, card_from_id, compute_card_id
from engine.game_state import GameState, Move
from engine.rules import (
    apply_move,
    can_move_to_foundation,
    can_stack_on_tableau,
    is_valid_move,
    is_valid_tableau_sequence,
)


def test_card_id_roundtrip():
    for cid in range(52):
        c = card_from_id(cid, face_up=True)
        assert c.card_id == cid
        assert compute_card_id(c.suit, c.rank) == cid
    assert Card.unknown().card_id == -1
    assert Card.unknown().is_unknown


def test_tableau_stacking_rules():
    red_8 = Card(HEARTS, 8, face_up=True)
    black_8 = Card(CLUBS, 8, face_up=True)
    black_9 = Card(SPADES, 9, face_up=True)
    red_9 = Card(DIAMONDS, 9, face_up=True)
    king_s = Card(SPADES, 13, face_up=True)

    assert can_stack_on_tableau(red_8, black_9)
    assert can_stack_on_tableau(black_8, red_9)
    assert not can_stack_on_tableau(red_8, red_9)
    assert not can_stack_on_tableau(black_8, black_9)
    assert can_stack_on_tableau(king_s, None)
    assert not can_stack_on_tableau(red_8, None)
    assert not can_stack_on_tableau(Card.unknown(face_up=True), black_9)
    assert not can_stack_on_tableau(red_8, Card(SPADES, 9, face_up=False))


def test_foundation_rules():
    ace_h = Card(HEARTS, 1, face_up=True)
    two_h = Card(HEARTS, 2, face_up=True)
    two_d = Card(DIAMONDS, 2, face_up=True)

    assert can_move_to_foundation(ace_h, ())
    assert not can_move_to_foundation(two_h, ())
    assert can_move_to_foundation(two_h, (ace_h,))
    assert not can_move_to_foundation(two_d, (ace_h,))


def test_sequence_validation():
    valid = (Card(SPADES, 9), Card(HEARTS, 8), Card(CLUBS, 7))
    invalid_colour = (Card(SPADES, 9), Card(CLUBS, 8))
    invalid_rank = (Card(SPADES, 9), Card(HEARTS, 7))
    assert is_valid_tableau_sequence(valid)
    assert not is_valid_tableau_sequence(invalid_colour)
    assert not is_valid_tableau_sequence(invalid_rank)
    assert not is_valid_tableau_sequence((Card(SPADES, 9, face_up=False), Card(HEARTS, 8)))


def test_draw_and_recycle_preserve_order():
    cards = (Card(HEARTS, 1, False), Card(SPADES, 2, False), Card(DIAMONDS, 3, False), Card(CLUBS, 4, False))
    state = GameState(stock=cards, draw_mode=1)

    for _ in range(4):
        m = Move("draw_stock", "stock", 0, "waste", 0, num_cards=1)
        assert is_valid_move(state, m)
        state = apply_move(state, m, validate=True)

    assert len(state.stock) == 0
    assert len(state.waste) == 4
    rec = Move("recycle_stock", "waste", 0, "stock", 0, num_cards=4)
    assert is_valid_move(state, rec)
    recycled = apply_move(state, rec, validate=True)
    assert recycled.stock == cards
    assert recycled.waste == ()
    assert recycled.stock_passes == 1


def test_draw_three_order():
    cards = (Card(HEARTS, 1, False), Card(SPADES, 2, False), Card(DIAMONDS, 3, False), Card(CLUBS, 4, False))
    state = GameState(stock=cards, draw_mode=3)
    m = Move("draw_stock", "stock", 0, "waste", 0, num_cards=3)
    nxt = apply_move(state, m, validate=True)
    assert len(nxt.stock) == 1
    assert len(nxt.waste) == 3
    # Top of stock (4C) was drawn first, then 3D, then 2S sits on top of waste.
    assert nxt.waste[-1].card_id == Card(SPADES, 2).card_id
    assert nxt.waste[-1].face_up
