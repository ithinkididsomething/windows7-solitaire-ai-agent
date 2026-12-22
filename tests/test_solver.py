"""Unit tests for the Solitaire mathematical solver and heuristics."""

from config.settings import SolverConfig
from engine.card import CLUBS, DIAMONDS, HEARTS, SPADES, Card
from engine.game_state import GameState
from solver.evaluator import evaluate_state, is_safe_to_foundation, possible_hidden_identities
from solver.planner import Planner
from solver.search import benchmark_algorithms, run_search


def _near_win_state() -> GameState:
    """Builds a 50/52 complete state requiring 2 moves to win."""
    foundations = (
        tuple(Card(HEARTS, r, True) for r in range(1, 14)),
        tuple(Card(DIAMONDS, r, True) for r in range(1, 14)),
        tuple(Card(CLUBS, r, True) for r in range(1, 13)),
        tuple(Card(SPADES, r, True) for r in range(1, 13)),
    )
    return GameState(
        foundations=foundations,
        tableau=((Card(CLUBS, 13, True),), (Card(SPADES, 13, True),), (), (), (), (), ()),
        draw_mode=1,
    )


def test_solver_wins_near_win_across_all_algorithms():
    state = _near_win_state()
    cfg = SolverConfig(max_states=2000, max_time_seconds=2.0)
    results = benchmark_algorithms(state, cfg)
    assert len(results) == 4
    for res in results:
        assert res.solved is True
        assert res.guaranteed is True
        assert len(res.moves) == 2


def test_solver_does_not_claim_guaranteed_with_unknown_cards():
    state = GameState.deal_random(seed=1, draw_mode=1, hide_unseen=True)
    cfg = SolverConfig(max_states=200, max_time_seconds=1.0)
    res = run_search(state, algorithm="astar", config=cfg)
    assert res.guaranteed is False
    # Constraint propagation should exclude the 7 visible tableau cards.
    assert len(possible_hidden_identities(state)) == 52 - state.visible_card_count


def test_safe_foundation_check():
    foundations = (
        (Card(HEARTS, 1, True), Card(HEARTS, 2, True)),
        (Card(DIAMONDS, 1, True), Card(DIAMONDS, 2, True)),
        (Card(CLUBS, 1, True),),
        (),
    )
    state = GameState(foundations=foundations)
    assert is_safe_to_foundation(Card(SPADES, 1, True), state)
    assert is_safe_to_foundation(Card(CLUBS, 2, True), state)
    # 3 of Clubs is safe because both red foundations (H, D) are at 2.
    assert is_safe_to_foundation(Card(CLUBS, 3, True), state)
    # 3 of Hearts is NOT safe because Spades foundation is still 0.
    assert not is_safe_to_foundation(Card(HEARTS, 3, True), state)


def test_planner_returns_moves_and_scores():
    state = GameState.deal_random(seed=12, draw_mode=1)
    planner = Planner(SolverConfig(max_states=400, max_time_seconds=1.0))
    res = planner.plan(state, algorithm="best_first")
    assert res.states_explored > 0
    assert planner.score_state(_near_win_state()) > planner.score_state(state)
