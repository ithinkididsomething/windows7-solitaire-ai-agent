"""Unit tests for real-time game analytics and card revelation tracking."""

from engine.card import CLUBS, DIAMONDS, HEARTS, SPADES, Card
from engine.game_state import GameState
from solver.analytics import GameAnalytics


def test_analytics_tracks_newly_revealed_and_unseen_pool():
    analytics = GameAnalytics()
    s1 = GameState(
        tableau=(
            (Card.unknown(face_up=False), Card(HEARTS, 8, face_up=True)),
            (Card(SPADES, 9, face_up=True),),
            (),
            (),
            (),
            (),
            (),
        ),
        foundations=((Card(DIAMONDS, 1, face_up=True),), (), (), ()),
    )
    ins1 = analytics.record(s1)
    assert ins1.turn == 1
    assert ins1.known_count == 3
    assert ins1.unknown_count == 49
    assert ins1.unseen_aces == 3
    assert len(ins1.newly_revealed) == 3

    # Reveal a new card (King of Clubs) and move 8H to T2
    s2 = GameState(
        tableau=(
            (Card(CLUBS, 13, face_up=True),),
            (Card(SPADES, 9, face_up=True), Card(HEARTS, 8, face_up=True)),
            (),
            (),
            (),
            (),
            (),
        ),
        foundations=((Card(DIAMONDS, 1, face_up=True),), (), (), ()),
    )
    ins2 = analytics.record(s2)
    assert ins2.turn == 2
    assert ins2.known_count == 4
    assert ins2.unknown_count == 48
    assert ins2.newly_revealed == ["K♣"]
    assert ins2.stagnation_turns == 0
    assert any(t.event == "moved" and "T1 -> T2" in t.detail for t in ins2.recent_transitions)


def test_analytics_detects_stagnation_without_revelations():
    analytics = GameAnalytics()
    s = GameState(tableau=((Card(HEARTS, 8, True),), (), (), (), (), (), ()))
    analytics.record(s)
    for _ in range(4):
        ins = analytics.record(s)
    assert ins.stagnation_turns == 4
    assert "Stagnation alert" in ins.summary()
