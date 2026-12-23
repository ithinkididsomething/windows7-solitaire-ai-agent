"""Unit tests for the compact FastState, strategy ranking, and <100ms AnytimeEngine."""

from engine.fast_state import (
    ALL_CARDS_MASK,
    apply_fast_move,
    from_game_state,
    generate_fast_moves,
)
from engine.game_state import GameState
from solver.anytime_engine import AnytimeEngine, LatencyBudget
from solver.benchmark import run_benchmark


def test_fast_state_bitmask_and_zobrist_invariants():
    gs = GameState.deal_random(seed=42, draw_mode=1, hide_unseen=False)
    fs = from_game_state(gs)
    assert fs.known_mask == ALL_CARDS_MASK
    assert fs.known_count == 52
    assert fs.unknown_count == 0

    moves = generate_fast_moves(fs)
    assert len(moves) >= 1
    nxt = apply_fast_move(fs, moves[0])
    assert nxt.zhash != fs.zhash
    assert nxt.known_count == 52


def test_anytime_engine_hits_100ms_budget_and_ranks_top5():
    gs = GameState.deal_random(seed=17, draw_mode=1, hide_unseen=False)
    engine = AnytimeEngine(budget=LatencyBudget(search_ms=45.0, eval_ms=10.0))
    res = engine.decide_from_game_state(gs, top_k=5)

    assert res.selected_move is not None
    assert len(res.ranked_moves) >= 1
    assert len(res.ranked_moves) <= 5
    # Verify structured JSON output schema
    data = res.to_dict()
    for key in (
        "state_id",
        "legal_moves",
        "candidates_evaluated",
        "search_states",
        "search_depth",
        "decision_time_ms",
        "ranked_moves",
        "selected_move",
    ):
        assert key in data
    # Should stay comfortably under the 100ms target (allowing small Windows timer jitter)
    assert res.decision_time_ms < 120.0


def test_benchmark_suite_runs_and_reports_metrics():
    summary = run_benchmark(num_deals=3, max_moves_per_deal=60, search_budget_ms=10.0)
    assert summary.deals_played == 3
    assert summary.avg_decision_ms > 0.0
    assert summary.p95_decision_ms >= summary.avg_decision_ms
    assert "Avg latency:" in summary.summary()


def test_engine_never_prefers_stock_draw_over_productive_board_move():
    from engine.card import CLUBS, HEARTS, SPADES, Card
    # Stock has unknown cards; Waste has 8H playable onto 9S in T2.
    gs = GameState(
        stock=tuple(Card.unknown(False) for _ in range(10)),
        waste=(Card(HEARTS, 8, True),),
        tableau=(
            (Card(CLUBS, 10, True),),
            (Card(SPADES, 9, True),),
            (), (), (), (), (),
        ),
    )
    dec = AnytimeEngine(budget=LatencyBudget(search_ms=30.0, eval_ms=5.0)).decide_from_game_state(gs, top_k=5)
    assert dec.selected_move is not None
    assert dec.selected_move.kind == "waste_to_tableau"


def test_engine_prefers_waiting_setup_move_that_unlocks_waste():
    from engine.card import CLUBS, DIAMONDS, HEARTS, SPADES, Card
    # Moving 5C from T1 (sitting on 7H) onto 6D in T2 unlocks T1's 7H for Waste's 6S!
    gs = GameState(
        stock=tuple(Card.unknown(False) for _ in range(10)),
        waste=(Card(SPADES, 6, True),),
        tableau=(
            (Card(HEARTS, 7, True), Card(CLUBS, 5, True)),
            (Card(DIAMONDS, 6, True),),
            (Card(SPADES, 9, True), Card(HEARTS, 8, True)),
            (), (), (), (),
        ),
    )
    dec = AnytimeEngine(budget=LatencyBudget(search_ms=25.0, eval_ms=5.0)).decide_from_game_state(gs, top_k=5)
    assert dec.selected_move is not None
    assert dec.selected_move.kind == "tableau_to_tableau"
    assert dec.selected_move.source_index == 0
    assert dec.selected_move.dest_index == 1


def test_foundation_move_maps_suit_to_physical_pile_index():
    from engine.card import CLUBS, DIAMONDS, SPADES, Card
    from engine.rules import is_valid_move
    # Clubs is in Foundation 1 (index 0), Diamonds in 2 (index 1), Spades in 3 (index 2).
    gs = GameState(
        waste=(Card(CLUBS, 2, True),),
        foundations=(
            (Card(CLUBS, 1, True),),
            (Card(DIAMONDS, 1, True), Card(DIAMONDS, 2, True)),
            (Card(SPADES, 1, True),),
            (),
        ),
    )
    dec = AnytimeEngine(budget=LatencyBudget(search_ms=25.0, eval_ms=5.0)).decide_from_game_state(gs, top_k=3)
    assert dec.selected_move is not None
    assert dec.selected_move.kind == "waste_to_foundation"
    assert dec.selected_move.dest_index == 0  # Foundation 1 (Clubs), NOT Foundation 3 (Spades)
    assert is_valid_move(gs, dec.selected_move) is True


def test_future_loop_mapper_prefers_novel_king_line_over_loop_and_draw():
    from engine.card import CLUBS, DIAMONDS, HEARTS, SPADES, Card
    from engine.fast_state import MV_T2T, apply_fast_move, from_game_state

    # Board has: T1=7H, T2=8S, T3=8C (ping-pongable), empty T4, Waste=KD (new King line!), Stock=unknowns
    gs = GameState(
        stock=tuple(Card.unknown(False) for _ in range(12)),
        waste=(Card(DIAMONDS, 13, True),),
        tableau=(
            (Card(HEARTS, 7, True),),
            (Card(SPADES, 8, True),),
            (Card(CLUBS, 8, True),),
            (), (), (), (),
        ),
    )
    fs = from_game_state(gs)
    # Mark moving 7H -> T2 as already visited
    from engine.fast_state import FastMove
    loop_mv = FastMove(MV_T2T, 0, 1, 0, 1, Card(HEARTS, 7, True).card_id, False)
    visited = {apply_fast_move(fs, loop_mv).zhash}
    played = {(MV_T2T, 0, 1, Card(HEARTS, 7, True).card_id)}

    dec = AnytimeEngine(budget=LatencyBudget(search_ms=30.0, eval_ms=5.0)).decide_from_game_state(
        gs, top_k=5, avoid_hashes=visited, played_move_sigs=played
    )
    assert dec.selected_move is not None
    # Must choose the novel King-line move (Waste KD -> empty column), NOT the looping 7H move or Draw!
    assert dec.selected_move.kind == "waste_to_tableau"
    assert dec.selected_move.card.rank == 13
