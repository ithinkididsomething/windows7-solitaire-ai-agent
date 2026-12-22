"""Unit tests for the belief-aware decision tree, UCT, stock macros, and no-clairvoyance."""

import random

from decision_engine.belief_state import BeliefState
from decision_engine.decision_tree import DecisionNode, ReusableDecisionTree
from decision_engine.stock_compression import compress_stock_opportunities
from decision_engine.strategic_evaluator import (
    analyze_foundation_dependency,
    evaluate_king_choice,
)
from decision_engine.uct_search import run_uct_search
from engine.card import CLUBS, DIAMONDS, HEARTS, SPADES, Card
from engine.fast_state import apply_fast_move, from_game_state, generate_fast_moves
from engine.game_state import GameState


def test_branch_expansion_and_tree_render():
    gs = GameState.deal_random(seed=42, draw_mode=1)
    fs = from_game_state(gs)
    tree, reports, sims = run_uct_search(fs, time_budget_ms=25.0, max_rollout_depth=10, seed=42)
    assert sims > 0
    assert len(reports) >= 1
    assert len(tree.root.children) >= 1
    rendered = tree.root.render(max_depth=2)
    assert "ROOT" in rendered
    assert "|--" in rendered


def test_chance_nodes_track_outcomes():
    gs = GameState.deal_random(seed=1, draw_mode=1)
    fs = from_game_state(gs)
    mv = generate_fast_moves(fs)[0]
    node = DecisionNode(state=fs)
    node.record_chance(mv, Card(HEARTS, 5, True).card_id, 0.7)
    node.record_chance(mv, Card(HEARTS, 5, True).card_id, 0.9)
    cn = node.chance_outcomes[mv][Card(HEARTS, 5, True).card_id]
    assert cn.visits == 2
    assert abs(cn.mean_value - 0.8) < 1e-6


def test_belief_updates_and_no_duplicates():
    gs = GameState.deal_random(seed=5, draw_mode=1, hide_unseen=True)
    fs = from_game_state(gs)
    belief = BeliefState.from_fast_state(fs)
    assert belief.unseen_count == 52 - fs.known_count

    sample_cid = belief.unseen_ids[0]
    updated = belief.reveal(sample_cid)
    assert updated.unseen_count == belief.unseen_count - 1
    assert updated.probability_of(sample_cid) == 0.0

    det = belief.sample_determinization(fs, random.Random(99))
    assert not det.has_unknown_cards


def test_stock_macros_respect_draw_rules():
    # Put Ace of Hearts as the 2nd drawn card in Draw-1
    stock = (Card(SPADES, 9, False), Card(HEARTS, 1, False), Card(CLUBS, 7, False))
    gs = GameState(stock=stock, draw_mode=1)
    fs = from_game_state(gs)
    macros = compress_stock_opportunities(fs, max_steps=3)
    assert len(macros) >= 1
    assert any(m.target_card_id == Card(HEARTS, 1, True).card_id and m.playable_on == "foundation" for m in macros)


def test_foundation_dependencies_block_unsafe_promotion():
    gs = GameState(
        foundations=(
            (Card(HEARTS, 1, True), Card(HEARTS, 2, True)),
            (),
            (),
            (),
        )
    )
    fs = from_game_state(gs)
    dep_ace = analyze_foundation_dependency(fs, Card(SPADES, 1, True).card_id)
    dep_two = analyze_foundation_dependency(fs, Card(SPADES, 2, True).card_id)
    dep_six = analyze_foundation_dependency(fs, Card(HEARTS, 6, True).card_id)
    assert dep_ace.safe is True
    assert dep_two.safe is True
    assert dep_six.safe is False
    assert dep_six.needed_by_tableau is True


def test_king_selection_prefers_supported_queen_jack():
    gs = GameState(
        tableau=(
            (Card(HEARTS, 12, True),),  # Red Queen supports Black King
            (Card(SPADES, 11, True),),  # Black Jack supports Red Queen
            (), (), (), (), (),
        )
    )
    fs = from_game_state(gs)
    black_k = evaluate_king_choice(fs, Card(CLUBS, 13, True).card_id)
    red_k = evaluate_king_choice(fs, Card(DIAMONDS, 13, True).card_id)
    assert black_k > red_k


def test_tree_reuse_advances_matching_child():
    gs = GameState.deal_random(seed=42, draw_mode=1)
    fs = from_game_state(gs)
    tree, reports, _ = run_uct_search(fs, time_budget_ms=20.0, seed=42)
    assert reports
    chosen = reports[0].move
    nxt = apply_fast_move(fs, chosen)
    reused = tree.advance_root(chosen, nxt)
    assert reused is True
    assert tree.reused_count == 1

    # Mismatched state forces safe tree reset
    other = from_game_state(GameState.deal_random(seed=99, draw_mode=1))
    reused2 = tree.advance_root(chosen, other)
    assert reused2 is False
    assert tree.reset_count == 1


def test_no_clairvoyance_root_state_stays_unmutated():
    gs = GameState.deal_random(seed=11, draw_mode=1, hide_unseen=True)
    fs = from_game_state(gs)
    orig_unknown = fs.unknown_count
    tree, reports, _ = run_uct_search(fs, time_budget_ms=20.0, seed=11)
    # Authoritative root state must STILL have the exact same hidden/unknown count
    assert tree.root.state.unknown_count == orig_unknown
    assert tree.root.state.has_unknown_cards is True
