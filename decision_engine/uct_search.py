"""Memory-driven, belief-aware PUCT / MCTS, Nested Rollout & Exact Deterministic planners.

Combines:
- Observation-consistent determinized MCTS/PUCT (NO clairvoyance leakage into root).
- Learned ValueModel + PolicyModel (pure NumPy, <0.02ms inference) blended smoothly
  with multistage early/mid/endgame heuristic evaluation.
- Persistent SQLite StrategicMemory pattern priors (bounded Bayesian adjustment only).
- Cycle-safe rollouts preventing ping-pong waste during simulation.
- Exact deterministic A*/DFS shortcut whenever all 52 cards are observed (`not has_unknown_cards`).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from decision_engine.belief_state import BeliefState
from decision_engine.decision_tree import DecisionNode, ReusableDecisionTree
from decision_engine.strategic_evaluator import (
    analyze_foundation_dependency,
    evaluate_king_choice,
    game_stage,
    multistage_evaluate,
)
from engine.fast_state import (
    CARD_RANK,
    MV_DRAW,
    MV_F2T,
    MV_RECYCLE,
    MV_T2F,
    MV_T2T,
    MV_W2F,
    MV_W2T,
    FastMove,
    FastState,
    apply_fast_move,
    fast_move_to_move,
    generate_fast_moves,
)

if TYPE_CHECKING:
    from learning.models import ModelBundle
    from memory.database import MemoryDB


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
    prior: float = 0.0

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "move": self.move_str,
            "visits": self.visits,
            "est_win_prob": round(self.est_win_prob, 4),
            "prior": round(self.prior, 4),
            "ci_95": [round(self.ci_low, 4), round(self.ci_high, 4)],
            "stage": self.stage,
            "reason": self.reason,
        }


def _heuristic_to_win_prob(score: float) -> float:
    """Maps multistage evaluation score monotonically into [0, 1] for rollout backup."""
    if score >= 99999.0:
        return 1.0
    x = max(-12.0, min(12.0, (score + 400.0) / 1500.0))
    return 1.0 / (1.0 + math.exp(-x))


def _evaluate_leaf(state: FastState, model_bundle: "ModelBundle | None") -> float:
    """Evaluates a rollout leaf using multistage heuristic blended with learned ValueModel."""
    if state.is_won:
        return 1.0
    heur_prob = _heuristic_to_win_prob(multistage_evaluate(state))
    if model_bundle is None:
        return heur_prob
    from learning.features import extract_state_features

    sf = extract_state_features(state)
    learned_prob = model_bundle.value_model.predict(sf)
    alpha = model_bundle.weight_blend
    return (1.0 - alpha) * heur_prob + alpha * learned_prob


def _heuristic_prior_logits(state: FastState, moves: list[FastMove]) -> np.ndarray:
    """Fast informed strategic priors over legal moves (stage & dependency aware)."""
    logits = np.zeros(len(moves), dtype=np.float32)
    stage = game_stage(state)
    for i, mv in enumerate(moves):
        k = mv.kind
        cid = mv.card_id
        s = 0.0
        if k in (MV_T2F, MV_W2F):
            if cid >= 0:
                dep = analyze_foundation_dependency(state, cid)
                if dep.safe or CARD_RANK[cid] <= 2:
                    s += 3.2 if stage == "endgame" else 2.5
                else:
                    # Caution on unsafe mid/high promotions
                    s += 0.35 if stage == "early" else 1.1
            if mv.reveals_hidden:
                s += 2.2
        elif k == MV_T2T:
            if mv.reveals_hidden:
                s += 2.9 if stage == "early" else 2.4
            elif cid >= 0 and CARD_RANK[cid] == 13 and not state.tableau[mv.dst]:
                kc = evaluate_king_choice(state, cid)
                s += (1.1 + kc / 55.0) if mv.card_idx > 0 else -2.5
            elif mv.card_idx == 0:
                s += 1.2
            else:
                s += 0.55
        elif k == MV_W2T:
            if cid >= 0 and CARD_RANK[cid] == 13 and not state.tableau[mv.dst]:
                s += 1.6 + evaluate_king_choice(state, cid) / 60.0
            else:
                s += 1.85
        elif k == MV_DRAW:
            # In Draw-1 every single stock card is directly accessible next pass, so probing
            # stock carries less lockout risk than in Draw-3.
            s += -0.25 if state.draw_mode == 1 else -0.75
        elif k == MV_RECYCLE:
            s += (-0.9 if state.draw_mode == 1 else -1.35) - min(1.5, state.stock_passes * 0.25)
        elif k == MV_F2T:
            s += -1.8
        logits[i] = s
    return logits


def compute_move_priors(
    state: FastState,
    moves: list[FastMove],
    model_bundle: "ModelBundle | None" = None,
    strategic_memory: "MemoryDB | None" = None,
    avoid_hashes: set[int] | None = None,
) -> tuple[list[float], np.ndarray, np.ndarray]:
    """Computes normalized action priors P(a | s) combining heuristic, PolicyModel, and MemoryDB.

    Returns (priors_list, state_features, candidate_action_features).
    """
    from learning.features import ACTION_TYPE_NAMES, extract_action_features, extract_state_features, pattern_signature

    sf = extract_state_features(state)
    n = len(moves)
    if n == 0:
        return [], sf, np.empty((0, 0), dtype=np.float32)

    a_feats = np.vstack([extract_action_features(state, mv) for mv in moves]).astype(np.float32)
    h_logits = _heuristic_prior_logits(state, moves)

    # Penalize immediately revisiting already-seen states
    if avoid_hashes:
        for i, mv in enumerate(moves):
            child = apply_fast_move(state, mv)
            if child.zhash in avoid_hashes and not child.is_won:
                h_logits[i] -= 4.5

    # Softmax heuristic priors
    h_shift = h_logits - float(np.max(h_logits))
    h_exp = np.exp(np.clip(h_shift, -15.0, 15.0))
    h_probs = h_exp / max(1e-12, float(np.sum(h_exp)))

    if model_bundle is not None:
        p_probs = model_bundle.policy_model.score_actions(sf, a_feats)
        alpha = model_bundle.weight_blend
        probs = (1.0 - alpha) * h_probs + alpha * p_probs
    else:
        probs = h_probs

    # Bounded Bayesian nudge from persistent SQLite StrategicMemory (never overrides rules!)
    if strategic_memory is not None:
        sigs = [pattern_signature(state, mv) for mv in moves]
        bulk = strategic_memory.get_patterns_bulk(sigs)
        if bulk:
            nudges = np.ones(n, dtype=np.float32)
            for i, (mv, sig) in enumerate(zip(moves, sigs)):
                atype = ACTION_TYPE_NAMES.get(mv.kind, "OTHER")
                hit = bulk.get((sig, atype))
                if hit is not None:
                    est_val, conf = hit
                    # Max ±25% multiplier scaled smoothly by statistical confidence
                    nudges[i] = max(0.75, min(1.25, 1.0 + (est_val - 0.5) * 0.50 * conf))
            probs = probs * nudges

    s = float(np.sum(probs))
    if s > 1e-12:
        probs = probs / s
    else:
        probs = np.full(n, 1.0 / n, dtype=np.float32)
    return [float(x) for x in probs], sf, a_feats


def _rollout_policy(
    state: FastState,
    rng: random.Random,
    last_move: FastMove | None = None,
) -> FastMove | None:
    """Ultra-fast informed rollout step (zero redundant apply_fast_move/zhash allocations)."""
    moves = generate_fast_moves(state, allow_foundation_rollback=False)
    if not moves:
        return None
    if len(moves) == 1:
        return moves[0]

    best_mv = moves[0]
    best_sc = -1e9
    found = state.foundations
    for mv in moves:
        k = mv.kind
        # Skip immediate tableau back-and-forth reversal inside rollout
        if (
            k == MV_T2T
            and last_move is not None
            and last_move.kind == MV_T2T
            and mv.src == last_move.dst
            and mv.dst == last_move.src
            and mv.card_id == last_move.card_id
        ):
            continue
        if k == MV_RECYCLE and state.stock_passes >= 4:
            continue
        cid = mv.card_id
        if k in (MV_T2F, MV_W2F):
            rank = CARD_RANK[cid] if cid >= 0 else 0
            sc = 3.2 if (rank <= 2 or (cid >= 0 and analyze_foundation_dependency(state, cid).safe)) else 0.7
            if mv.reveals_hidden:
                sc += 2.2
        elif k == MV_T2T:
            sc = 3.0 if mv.reveals_hidden else (1.5 if (cid >= 0 and CARD_RANK[cid] == 13 and mv.card_idx > 0) else 0.4)
        elif k == MV_W2T:
            sc = 2.0
        elif k == MV_DRAW:
            sc = -0.3
        else:
            sc = -1.2
        sc += rng.random() * 0.9
        if sc > best_sc:
            best_sc = sc
            best_mv = mv
    return best_mv


def solve_deterministic_winning_line(
    root_state: FastState,
    time_budget_ms: float = 40.0,
    max_nodes: int = 8000,
) -> list[FastMove] | None:
    """Exact cycle-safe DFS/best-first solver used when all 52 cards are verified known."""
    if root_state.has_unknown_cards:
        return None
    if root_state.is_won:
        return []
    deadline = time.perf_counter() + time_budget_ms / 1000.0
    visited: set[int] = {root_state.zhash}
    # Stack holds (state, path_so_far) — expand most promising first via reverse push
    stack: list[tuple[FastState, list[FastMove]]] = [(root_state, [])]
    nodes = 0
    while stack and nodes < max_nodes and time.perf_counter() < deadline:
        cur, path = stack.pop()
        if len(path) >= 120:
            continue
        mvs = generate_fast_moves(cur, allow_foundation_rollback=False)
        if not mvs:
            continue
        logits = _heuristic_prior_logits(cur, mvs)
        ordered = [mvs[i] for i in np.argsort(logits)]  # ascending so pop() hits highest
        for mv in ordered:
            if mv.kind == MV_RECYCLE and cur.stock_passes >= 8:
                continue
            nxt = apply_fast_move(cur, mv)
            if nxt.is_won:
                return path + [mv]
            if nxt.zhash in visited:
                continue
            visited.add(nxt.zhash)
            nodes += 1
            stack.append((nxt, path + [mv]))
    return None


def run_uct_search(
    root_state: FastState,
    time_budget_ms: float = 60.0,
    exploration_c: float = 1.25,
    max_rollout_depth: int = 12,
    seed: int = 0,
    tree: ReusableDecisionTree | None = None,
    model_bundle: "ModelBundle | None" = None,
    strategic_memory: "MemoryDB | None" = None,
    avoid_hashes: set[int] | None = None,
    min_simulations: int = 2,
    max_simulations: int = 350,
) -> tuple[ReusableDecisionTree, list[TreeCandidateReport], int]:
    """Runs belief-aware PUCT / MCTS within `time_budget_ms`.

    Uses observation-consistent sampling without replacement inside rollouts only
    (no clairvoyance leakage into root action selection).
    """
    rng = random.Random(seed)
    belief = BeliefState.from_fast_state(root_state)
    rtree = tree if tree is not None and tree.root.state.zhash == root_state.zhash else ReusableDecisionTree(root_state)
    root = rtree.root
    stage = game_stage(root_state)

    if not root.untried_moves and not root.children:
        legal = generate_fast_moves(root_state, allow_foundation_rollback=True)
        if not legal:
            return rtree, [], 0
        priors, _, _ = compute_move_priors(root_state, legal, model_bundle, strategic_memory, avoid_hashes)
        order = sorted(range(len(legal)), key=lambda i: priors[i], reverse=True)
        root.untried_moves = [legal[i] for i in order]
        root.untried_priors = {legal[i]: priors[i] for i in order}

    # Exact deterministic shortcut if every card is known
    if not root_state.has_unknown_cards and root.visits == 0:
        win_line = solve_deterministic_winning_line(root_state, time_budget_ms=min(30.0, time_budget_ms * 0.5))
        if win_line:
            mv0 = win_line[0]
            mv_desc = fast_move_to_move(root_state, mv0).describe()
            child = DecisionNode(
                state=apply_fast_move(root_state, mv0),
                parent=root,
                action_from_parent=mv0,
                depth=1,
                visits=1,
                total_value=1.0,
                prior=1.0,
            )
            root.children[mv0] = child
            root.visits = 1
            root.total_value = 1.0
            root.untried_moves = [m for m in root.untried_moves if m != mv0]
            return rtree, [
                TreeCandidateReport(
                    rank=1,
                    move=mv0,
                    move_str=mv_desc,
                    visits=1,
                    est_win_prob=1.0,
                    ci_low=0.95,
                    ci_high=1.0,
                    stage=stage,
                    reason=f"Verified deterministic winning line ({len(win_line)} moves)",
                    prior=1.0,
                )
            ], 1

    deadline = time.perf_counter() + time_budget_ms / 1000.0
    simulations = 0
    use_puct = True

    while simulations < max_simulations and (simulations < min_simulations or time.perf_counter() < deadline):
        node = root
        sim_state = belief.sample_determinization(root_state, rng) if root_state.has_unknown_cards else root_state

        # 1. Selection via PUCT (informed by learned policy priors) or classic UCT
        path_nodes = [node]
        seen_path: set[int] = {sim_state.zhash}
        while not node.untried_moves and node.children:
            if use_puct:
                node = max(node.children.values(), key=lambda ch: ch.puct_score(exploration_c))
            else:
                node = max(node.children.values(), key=lambda ch: ch.uct_score(exploration_c))
            path_nodes.append(node)
            if node.action_from_parent is not None:
                sim_state = apply_fast_move(sim_state, node.action_from_parent)
            if sim_state.is_won or sim_state.zhash in seen_path:
                break
            seen_path.add(sim_state.zhash)

        # 2. Expansion (highest-prior untried move first)
        if node.untried_moves and not sim_state.is_won and node.depth < 14:
            mv = node.untried_moves.pop(0)
            pr = node.untried_priors.get(mv, 0.25)
            sim_child = apply_fast_move(sim_state, mv)
            obs_child = apply_fast_move(node.state, mv)
            child_legal = generate_fast_moves(obs_child, allow_foundation_rollback=False)
            c_order = child_legal
            c_priors: dict[FastMove, float] = {}
            if child_legal:
                hl = _heuristic_prior_logits(obs_child, child_legal)
                hl_s = hl - float(np.max(hl))
                ex = np.exp(np.clip(hl_s, -15.0, 15.0))
                pr_arr = ex / max(1e-12, float(np.sum(ex)))
                oi = sorted(range(len(child_legal)), key=lambda idx: pr_arr[idx], reverse=True)
                c_order = [child_legal[idx] for idx in oi]
                c_priors = {child_legal[idx]: float(pr_arr[idx]) for idx in oi}
            child = DecisionNode(
                state=obs_child,
                parent=node,
                action_from_parent=mv,
                depth=node.depth + 1,
                prior=pr,
                untried_moves=c_order,
                untried_priors=c_priors,
            )
            node.children[mv] = child
            node = child
            sim_state = sim_child
            path_nodes.append(node)

        # 3. Fast cycle-safe rollout simulation
        cur = sim_state
        rollout_seen: set[int] = {cur.zhash}
        last_rm: FastMove | None = node.action_from_parent
        for _ in range(max_rollout_depth):
            if cur.is_won:
                break
            mv_r = _rollout_policy(cur, rng, last_move=last_rm)
            if mv_r is None:
                break
            cur = apply_fast_move(cur, mv_r)
            last_rm = mv_r
            if cur.zhash in rollout_seen:
                break
            rollout_seen.add(cur.zhash)

        value = _evaluate_leaf(cur, model_bundle=model_bundle)
        simulations += 1

        # 4. Backpropagation
        for pn in path_nodes:
            pn.visits += 1
            pn.total_value += value

    # Penalize root children returning straight to visited states (without banning genuine wins)
    def _rank_key(ch: DecisionNode) -> tuple[float, int]:
        val = ch.win_probability_estimate()
        if avoid_hashes and ch.state.zhash in avoid_hashes and not ch.state.is_won:
            val -= 0.40
        return val + 0.08 * ch.prior, ch.visits

    ordered = sorted(root.children.values(), key=_rank_key, reverse=True)
    reports: list[TreeCandidateReport] = []
    for rank_i, ch in enumerate(ordered[:5], start=1):
        mv = ch.action_from_parent
        if mv is None:
            continue
        lo, hi = ch.wilson_ci_95()
        mv_desc = fast_move_to_move(root_state, mv).describe()
        if mv.reveals_hidden:
            reason = f"Reveals hidden card (p={ch.prior:.2f}, n={ch.visits})"
        elif avoid_hashes and ch.state.zhash in avoid_hashes:
            reason = f"Loop penalty applied (n={ch.visits})"
        else:
            reason = f"PUCT value across {ch.visits} sim(s), prior={ch.prior:.2f}"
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
                prior=ch.prior,
            )
        )
    return rtree, reports, simulations


def nested_rollout_choose(
    root_state: FastState,
    rollouts_per_move: int = 3,
    depth: int = 16,
    seed: int = 0,
    model_bundle: "ModelBundle | None" = None,
) -> tuple[FastMove | None, float]:
    """Selects a root move by comparing multistage rollout outcomes."""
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
            seen: set[int] = {cur.zhash}
            last_rm: FastMove | None = mv
            for _ in range(depth):
                if cur.is_won:
                    break
                nxt_mv = _rollout_policy(cur, rng, last_move=last_rm)
                if nxt_mv is None:
                    break
                cur = apply_fast_move(cur, nxt_mv)
                last_rm = nxt_mv
                if cur.zhash in seen:
                    break
                seen.add(cur.zhash)
            total += _evaluate_leaf(cur, model_bundle=model_bundle)
        avg = total / rollouts_per_move
        if avg > best_val:
            best_val = avg
            best_mv = mv
    return best_mv, max(0.0, min(1.0, best_val))
