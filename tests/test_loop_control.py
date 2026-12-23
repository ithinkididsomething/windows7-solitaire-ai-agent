"""Automated test suite covering all 8 loop-detection & cycle-prevention scenarios."""

import numpy as np

from engine.card import CLUBS, DIAMONDS, HEARTS, SPADES, Card
from engine.fast_state import (
    MV_DRAW,
    MV_F2T,
    MV_RECYCLE,
    MV_T2F,
    MV_T2T,
    FastMove,
    apply_fast_move,
    from_game_state,
)
from engine.game_state import GameState
from perception.board_detection import Box
from perception.card_recognition import CardRecognizer
from solver.anytime_engine import AnytimeEngine, LatencyBudget
from solver.loop_control import (
    ExecutionWatchdog,
    GroupedLogger,
    LoopController,
    StateVersionGuard,
    is_immediate_reversal,
)


def test_1_tableau_reversal_detected():
    gs = GameState(
        tableau=(
            (Card(HEARTS, 8, True),),
            (Card(SPADES, 9, True),),
            (Card(CLUBS, 9, True),),
            (), (), (), (),
        )
    )
    fs0 = from_game_state(gs)
    ctrl = LoopController()
    ctrl.observe_state(fs0, 2)

    m1 = FastMove(MV_T2T, 0, 1, 0, 1, Card(HEARTS, 8, True).card_id, False)
    fs1 = apply_fast_move(fs0, m1)
    ctrl.record_move(m1)
    ctrl.observe_state(fs1, 2)

    m2 = FastMove(MV_T2T, 1, 0, 1, 1, Card(HEARTS, 8, True).card_id, False)
    fs2 = apply_fast_move(fs1, m2)
    assert is_immediate_reversal(m1, m2)
    penalize, reason = ctrl.should_penalize_move(fs1, m2, fs2)
    assert penalize is True
    assert "reversal" in reason.lower()


def test_2_foundation_reversal_allows_strategic_return():
    gs = GameState(
        foundations=(
            (Card(HEARTS, 1, True), Card(HEARTS, 2, True), Card(HEARTS, 3, True)),
            (), (), (),
        ),
        tableau=(
            (Card(SPADES, 4, True),),
            (Card.unknown(False), Card(CLUBS, 2, True)),
            (), (), (), (), (),
        ),
    )
    fs0 = from_game_state(gs)
    ctrl = LoopController()
    ctrl.observe_state(fs0, 2)
    m_back = FastMove(MV_F2T, HEARTS, 0, 2, 1, Card(HEARTS, 3, True).card_id, False)
    fs1 = apply_fast_move(fs0, m_back)
    ctrl.record_move(m_back)

    m_up = FastMove(MV_T2F, 0, HEARTS, 1, 1, Card(HEARTS, 3, True).card_id, False)
    fs2 = apply_fast_move(fs1, m_up)
    assert is_immediate_reversal(m_back, m_up)
    # Returning a card to the foundation increases foundation_count -> strategically justified
    penalize, _ = ctrl.should_penalize_move(fs1, m_up, fs2)
    assert penalize is False


def test_3_stock_recycling_cycle_detected():
    cards = (Card(HEARTS, 1, False), Card(CLUBS, 2, False))
    fs = from_game_state(GameState(stock=cards, draw_mode=1))
    ctrl = LoopController()
    assert ctrl.observe_state(fs, 1) is False

    fs = apply_fast_move(fs, FastMove(MV_DRAW, 0, 0, -1, 1, -1, False))
    ctrl.observe_state(fs, 1)
    fs = apply_fast_move(fs, FastMove(MV_DRAW, 0, 0, -1, 1, -1, False))
    ctrl.observe_state(fs, 1)
    fs = apply_fast_move(fs, FastMove(MV_RECYCLE, 0, 0, -1, 2, -1, False))
    assert ctrl.observe_state(fs, 1) is True
    assert ctrl.stock_cycles_detected >= 1


def test_4_search_terminates_with_reversible_moves():
    gs = GameState(
        tableau=(
            (Card(HEARTS, 8, True),),
            (Card(SPADES, 9, True),),
            (Card(CLUBS, 9, True),),
            (Card(DIAMONDS, 10, True),),
            (), (), (),
        )
    )
    engine = AnytimeEngine(budget=LatencyBudget(search_ms=30.0, eval_ms=5.0))
    dec = engine.decide_from_game_state(gs, top_k=5)
    assert dec.selected_move is not None
    assert dec.decision_time_ms < 100.0
    assert dec.duplicates_rejected >= 0


def test_5_no_available_moves_returns_none():
    gs = GameState(
        tableau=((Card.unknown(True),), (), (), (), (), (), ()),
    )
    dec = AnytimeEngine().decide_from_game_state(gs)
    assert dec.legal_moves == 0
    assert dec.selected_move is None
    assert dec.termination_reason == "no_legal_moves"


def test_6_recognition_failure_cached_as_unknown():
    rec = CardRecognizer(enable_ocr=False)
    # Bright white card with unreadable random noise (guaranteed low confidence)
    img = np.full((300, 210, 3), 245, dtype=np.uint8)
    img[30:70, 15:40] = (40, 40, 40)
    box = Box(0, 0, 210, 300)
    r1 = rec.recognize_card(img, box, full_card_height=300)
    r2 = rec.recognize_card(img, box, full_card_height=300)
    assert r1.status == "unknown_visible"
    assert r2 is r1  # Served directly from crop-hash cache without repeating matching


def test_7_failed_mouse_action_watchdog_limits_retries():
    wd = ExecutionWatchdog(max_retries_per_action=3, base_backoff_s=0.05)
    ok1, b1 = wd.record_failure("hash1", "drag_t1_t2")
    ok2, b2 = wd.record_failure("hash1", "drag_t1_t2")
    ok3, b3 = wd.record_failure("hash1", "drag_t1_t2")
    assert ok1 is True and b1 == 0.05
    assert ok2 is True and b2 == 0.10
    assert ok3 is False and b3 == 0.0


def test_8_stale_search_result_rejected_by_version_guard():
    guard = StateVersionGuard()
    v_search = guard.version
    assert guard.is_fresh(v_search) is True
    guard.bump()  # Board changed while search was running
    assert guard.is_fresh(v_search) is False


def test_grouped_logger_prevents_flooding():
    gl = GroupedLogger(max_emit_per_key=2)
    emits = [gl.should_emit("dup")[0] for _ in range(8)]
    assert emits.count(True) == 2


def test_loop_breaker_skips_same_card_bounce_and_draw_loop():
    from types import SimpleNamespace
    ctrl = LoopController()
    c7 = Card(HEARTS, 7, True).card_id
    c9 = Card(SPADES, 9, True).card_id
    # Bounce card 7 twice between T1 and T2/T3
    ctrl.record_move(FastMove(MV_T2T, 0, 1, 0, 1, c7, False))
    ctrl.record_move(FastMove(MV_T2T, 1, 2, 0, 1, c7, False))

    cand_bounce = SimpleNamespace(rank=1, move=FastMove(MV_T2T, 2, 3, 0, 1, c7, False), move_str="bounce 7")
    cand_fresh = SimpleNamespace(rank=2, move=FastMove(MV_T2T, 4, 5, 0, 1, c9, False), move_str="move 9")
    picked = ctrl.select_loop_breaking_move([cand_bounce, cand_fresh])
    assert picked is cand_fresh

    # Repeated draw loop detection (only after a full pass of 8 draws)
    ctrl2 = LoopController()
    for _ in range(8):
        ctrl2.record_move(FastMove(MV_DRAW, 0, 0, -1, 3, -1, False))
    sim, reason = ctrl2.is_similar_to_recent(FastMove(MV_DRAW, 0, 0, -1, 3, -1, False))
    assert sim is True
    assert "draw" in reason.lower()


def test_sideways_tableau_shuffle_loses_to_stock_draw():
    # Exact pattern from rea_1798033943696_3f837022:
    # Moving 10C from JH to JD exposes JH (not a foundation card, no waste card to land)
    # -> pure sideways shuffle must score BELOW drawing from stock!
    gs = GameState(
        stock=(Card(SPADES, 4, False), Card(HEARTS, 5, False), Card(CLUBS, 6, False)),
        draw_mode=3,
        tableau=(
            (Card.unknown(False), Card(HEARTS, 11, True), Card(CLUBS, 10, True), Card(DIAMONDS, 9, True)),
            (Card.unknown(False), Card(DIAMONDS, 11, True)),
            (), (), (), (), (),
        ),
    )
    engine = AnytimeEngine(budget=LatencyBudget(search_ms=20.0, eval_ms=5.0))
    dec = engine.decide_from_game_state(gs, top_k=5)
    assert dec.selected_move is not None
    assert dec.selected_move.kind == "draw_stock"


def test_multi_card_bounce_detected_over_12_move_window():
    ctrl = LoopController()
    c10c = Card(CLUBS, 10, True).card_id
    c6s = Card(SPADES, 6, True).card_id
    c9s = Card(SPADES, 9, True).card_id
    # Interleave different cards so the 4-move window would have missed c10c repeating
    ctrl.record_move(FastMove(MV_T2T, 0, 3, 1, 7, c10c, False))
    ctrl.record_move(FastMove(MV_T2T, 5, 6, 1, 1, c9s, False))
    ctrl.record_move(FastMove(MV_T2T, 0, 2, 1, 3, c6s, False))
    ctrl.record_move(FastMove(MV_T2T, 3, 0, 1, 7, c10c, False))
    ctrl.record_move(FastMove(MV_T2T, 6, 5, 1, 1, c9s, False))
    ctrl.record_move(FastMove(MV_T2T, 2, 0, 1, 3, c6s, False))
    sim, reason = ctrl.is_similar_to_recent(FastMove(MV_T2T, 0, 3, 1, 7, c10c, False), window=12)
    assert sim is True
    assert "repeatedly" in reason.lower()
