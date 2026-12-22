"""Belief-aware UCT / MCTS and Nested Rollout planners for Klondike Solitaire."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

from decision_engine.belief_state import BeliefState
from decision_engine.decision_tree import DecisionNode, ReusableDecisionTree
from decision_engine.strategic_evaluator import game_stage, multistage_evaluate
from engine.fast_state import (
    MV_T2F,
    MV_W2F,
    FastMove,
    FastState,
    apply_fast_move,
    fast_move_to_move,
    generate_fast_moves,
)


@dataclass
class TreeCandidateReport:
    rank: int
    move: FastMove
    move_str: str
    visits: int
    est_win_prob: float
    ci_low: float
    ci_high: float
    stage: str
    reason: str

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "move": self.move_str,
            "visits": self.visits,
            "est_win_prob": round(self.est_win_prob, 4),
            "ci_95": [round(self.ci_low, 4), round(self.ci_high, 4)],
            "stage": self.stage,
            "reason": self.reason,
        }


def _heuristic_to_win_prob(score: float) -> float:
    """Maps multistage evaluation score monotonically into [0, 1] for rollout value backup."""
    if score >= 99999.0:
        return 1.0
    # Smooth sigmoid centered around mid-game progress (~ -500)
    x = max(-12.0, min(12.0, (score + 600.0) / 1400.0))
    import math
    return 1.0 / (1.0 + math.exp(-x))


def _rollout_policy(state: FastState, rng: random.Random) -> FastMove | None:
    moves = generate_fast_moves(state, allow_foundation_rollback=False)
    if not moves:
        return None
    # Fast informed rollout prior: prefer reveals and foundation advances
    scored: list[tuple[float, FastMove]] = []
    for mv in moves:
        p = 0.0
        if mv.reveals_hidden:
            p += 50.0
        if mv.kind in (MV_T2F, MV_W2F):
            p += 40.0
        p += rng.random() * 12.0
        scored.append((p, mv))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def run_uct_search(
    root_state: FastState,
    time_budget_ms: float = 65.0,
    exploration_c: float = 1.15,
    max_rollout_depth: int = 18,
    seed: int = 0,
    tree: ReusableDecisionTree | None = None,
) -> tuple[ReusableDecisionTree, list[TreeCandidateReport], int]:
    """Runs belief-aware UCT / MCTS within `time_budget_ms`.

    Uses observation-consistent sampling without replacement inside rollouts only
    (no clairvoyance leakage into root action selection).
    """
    rng = random.Random(seed)
    belief = BeliefState.from_fast_state(root_state)
    rtree = tree if tree is not None and tree.root.state.zhash == root_state.zhash else ReusableDecisionTree(root_state)
    root = rtree.root
    if not root.untried_moves and not root.children:
        root.untried_moves = generate_fast_moves(root_state, allow_foundation_rollback=True)

    deadline = time.perf_counter() + time_budget_ms / 1000.0
    stage = game_stage(root_state)
    simulations = 0

    while time.perf_counter() < deadline:
        node = root
        # Sample one consistent deck determinization for hidden-card simulation ONLY
        sim_state = belief.sample_determinization(root_state, rng) if root_state.has_unknown_cards else root_state

        # 1. Selection
        path_nodes = [node]
        while not node.untried_moves and node.children:
            node = max(node.children.values(), key=lambda ch: ch.uct_score(exploration_c))
            path_nodes.append(node)
            if node.action_from_parent is not None:
                sim_state = apply_fast_move(sim_state, node.action_from_parent)
            if sim_state.is_won:
                break

        # 2. Expansion
        if node.untried_moves and not sim_state.is_won:
            mv = node.untried_moves.pop(0)
            sim_child = apply_fast_move(sim_state, mv)
            obs_child = apply_fast_move(node.state, mv)
            child = DecisionNode(
                state=obs_child,
                parent=node,
                action_from_parent=mv,
                depth=node.depth + 1,
                untried_moves=generate_fast_moves(obs_child, allow_foundation_rollback=False),
            )
            node.children[mv] = child
            node = child
            sim_state = sim_child
            path_nodes.append(node)

        # 3. Rollout simulation (bounded depth, no clairvoyance stored back to root)
        cur = sim_state
        for _ in range(max_rollout_depth):
            if cur.is_won:
                break
            mv_r = _rollout_policy(cur, rng)
            if mv_r is None:
                break
            cur = apply_fast_move(cur, mv_r)

        value = _heuristic_to_win_prob(multistage_evaluate(cur))
        simulations += 1

        # 4. Backpropagation
        for pn in path_nodes:
            pn.visits += 1
            pn.total_value += value

    # Rank root children by estimated win probability (with visits tie-breaker)
    reports: list[TreeCandidateReport] = []
    ordered = sorted(
        root.children.values(),
        key=lambda ch: (ch.win_probability_estimate(), ch.visits),
        reverse=True,
    )
    for rank_i, ch in enumerate(ordered[:5], start=1):
        mv = ch.action_from_parent
        if mv is None:
            continue
        lo, hi = ch.wilson_ci_95()
        mv_desc = fast_move_to_move(root_state, mv).describe()
        reason = "Reveals hidden card" if mv.reveals_hidden else f"UCT value across {ch.visits} simulation(s)"
        reports.append(
            TreeCandidateReport(
                rank=rank_i,
                move=mv,
                move_str=mv_desc,
                visits=ch.visits,
                est_win_prob=ch.win_probability_estimate(),
                ci_low=lo,
                ci_high=hi,
                stage=stage,
                reason=reason,
            )
        )
    return rtree, reports, simulations


def nested_rollout_choose(
    root_state: FastState,
    rollouts_per_move: int = 3,
    depth: int = 16,
    seed: int = 0,
) -> tuple[FastMove | None, float]:
    """Selects a root move by comparing multistage heuristic rollout outcomes."""
    rng = random.Random(seed)
    belief = BeliefState.from_fast_state(root_state)
    moves = generate_fast_moves(root_state, allow_foundation_rollback=False)
    if not moves:
        return None, 0.0

    best_mv = moves[0]
    best_val = float("-inf")
    for mv in moves:
        total = 0.0
        for _ in range(rollouts_per_move):
            det = belief.sample_determinization(root_state, rng) if root_state.has_unknown_cards else root_state
            cur = apply_fast_move(det, mv)
            for _ in range(depth):
                if cur.is_won:
                    break
                nxt_mv = _rollout_policy(cur, rng)
                if nxt_mv is None:
                    break
                cur = apply_fast_move(cur, nxt_mv)
            total += multistage_evaluate(cur)
        avg = total / rollouts_per_move
        if avg > best_val:
            best_val = avg
            best_mv = mv
    return best_mv, _heuristic_to_win_prob(best_val)
