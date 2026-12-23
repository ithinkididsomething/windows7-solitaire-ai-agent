"""High-performance <100ms anytime lookahead search & decision engine.

Latency budget (configurable):
- Incremental state update:  5ms
- Legal move generation:     5ms
- Strategic evaluation:     10ms
- Lookahead search:         60ms
- Selection & dispatch:     20ms
Total target:              100ms
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from engine.fast_state import (
    FastMove,
    FastState,
    apply_fast_move,
    fast_move_to_move,
    from_game_state,
    generate_fast_moves,
)
from engine.game_state import GameState, Move
from solver.strategy import (
    RankedCandidate,
    StrategyWeights,
    compute_confidence,
    evaluate_fast_state,
    immediate_move_score,
)


@dataclass
class LatencyBudget:
    state_update_ms: float = 5.0
    move_gen_ms: float = 5.0
    eval_ms: float = 10.0
    search_ms: float = 60.0
    dispatch_ms: float = 20.0

    @property
    def total_ms(self) -> float:
        return self.state_update_ms + self.move_gen_ms + self.eval_ms + self.search_ms + self.dispatch_ms


@dataclass
class DecisionResult:
    """Structured decision output for every turn (JSON-serializable)."""

    state_id: str
    legal_moves: int
    candidates_evaluated: int
    search_states: int
    unique_states: int
    duplicates_rejected: int
    search_depth: int
    avg_branching_factor: float
    decision_time_ms: float
    stage_timings_ms: dict[str, float]
    termination_reason: str
    ranked_moves: list[RankedCandidate]
    selected_move: Move | None
    selected_fast_move: FastMove | None

    def pick_best_allowed(self, blocked_move_strs: set[str]) -> RankedCandidate | None:
        """Walks down ranked candidates from optimal (#1) to lowest until an allowed move is found."""
        for cand in self.ranked_moves:
            if cand.move_str not in blocked_move_strs:
                return cand
        return None

    def to_dict(self) -> dict:
        return {
            "state_id": self.state_id,
            "legal_moves": self.legal_moves,
            "candidates_evaluated": self.candidates_evaluated,
            "search_states": self.search_states,
            "unique_states": self.unique_states,
            "duplicates_rejected": self.duplicates_rejected,
            "search_depth": self.search_depth,
            "avg_branching_factor": round(self.avg_branching_factor, 2),
            "decision_time_ms": round(self.decision_time_ms, 2),
            "stage_timings_ms": {k: round(v, 3) for k, v in self.stage_timings_ms.items()},
            "termination_reason": self.termination_reason,
            "ranked_moves": [c.to_dict() for c in self.ranked_moves[:5]],
            "selected_move": self.selected_move.describe() if self.selected_move else None,
        }


class AnytimeEngine:
    """Fast anytime iterative-deepening Klondike decision engine."""

    def __init__(
        self,
        budget: LatencyBudget | None = None,
        weights: StrategyWeights | None = None,
        max_stock_recycles: int = 12,
        decision_log_path: Path | None = None,
    ) -> None:
        self.budget = budget or LatencyBudget()
        self.weights = weights or StrategyWeights()
        self.max_stock_recycles = max_stock_recycles
        self.decision_log_path = decision_log_path

    def decide_from_game_state(
        self,
        state: GameState,
        top_k: int = 5,
        avoid_hashes: set[int] | None = None,
        played_move_sigs: set[tuple[int, int, int, int]] | None = None,
    ) -> DecisionResult:
        t0 = time.perf_counter()
        fstate = from_game_state(state)
        update_ms = (time.perf_counter() - t0) * 1000.0
        return self.decide(
            fstate,
            top_k=top_k,
            pre_elapsed_update_ms=update_ms,
            avoid_hashes=avoid_hashes,
            game_state=state,
            played_move_sigs=played_move_sigs,
        )

    def _predicts_future_loop(
        self,
        start_state: FastState,
        avoid: set[int],
        max_plies: int = 3,
    ) -> bool:
        """Maps up to `max_plies` future moves to detect if a branch collapses into a loop.

        Stops early (returns False) if the branch wins, reveals a hidden card,
        advances a foundation, or has an unvisited non-draw continuation.
        """
        if start_state.is_won or start_state.zhash in avoid:
            return start_state.zhash in avoid and not start_state.is_won

        local_path = {start_state.zhash}
        cur = start_state
        for _ in range(max_plies):
            mvs = generate_fast_moves(cur, allow_foundation_rollback=False)
            if not mvs:
                return False
            # Any move revealing a hidden card or advancing a foundation is genuine progress
            if any(m.reveals_hidden or m.kind in (2, 3) for m in mvs):
                return False
            next_states = [apply_fast_move(cur, m) for m in mvs if m.kind not in (5, 6)]
            if not next_states:
                return False
            novel = [ns for ns in next_states if ns.zhash not in avoid and ns.zhash not in local_path]
            if not novel:
                return True
            cur = max(novel, key=lambda ns: evaluate_fast_state(ns, self.weights))
            local_path.add(cur.zhash)
        return False

    def decide(
        self,
        state: FastState,
        top_k: int = 5,
        pre_elapsed_update_ms: float = 0.0,
        avoid_hashes: set[int] | None = None,
        game_state: GameState | None = None,
        played_move_sigs: set[tuple[int, int, int, int]] | None = None,
    ) -> DecisionResult:
        total_start = time.perf_counter()
        # Allocate actual search deadline inside the 100ms total budget.
        search_deadline = total_start + (self.budget.search_ms + self.budget.eval_ms) / 1000.0

        # Stage 1: Legal move generation
        mg_start = time.perf_counter()
        legal = generate_fast_moves(state, allow_foundation_rollback=True)
        mg_ms = (time.perf_counter() - mg_start) * 1000.0

        if not legal:
            elapsed = (time.perf_counter() - total_start) * 1000.0 + pre_elapsed_update_ms
            return DecisionResult(
                state_id=f"{state.zhash:016x}",
                legal_moves=0,
                candidates_evaluated=0,
                search_states=0,
                unique_states=1,
                duplicates_rejected=0,
                search_depth=0,
                avg_branching_factor=0.0,
                decision_time_ms=elapsed,
                stage_timings_ms={
                    "state_update": pre_elapsed_update_ms,
                    "move_gen": mg_ms,
                    "eval": 0.0,
                    "search": 0.0,
                },
                termination_reason="no_legal_moves",
                ranked_moves=[],
                selected_move=None,
                selected_fast_move=None,
            )

        # Stage 2: Immediate scoring & initial ranking (anytime baseline ready immediately!)
        ev_start = time.perf_counter()
        candidate_info: list[tuple[FastMove, float, str, float, FastState, float]] = []
        avoid = avoid_hashes or set()
        played = played_move_sigs or set()
        for fm in legal:
            imm_score, reason, risk = immediate_move_score(state, fm, self.weights)
            child = apply_fast_move(state, fm)
            child_eval = evaluate_fast_state(child, self.weights)
            move_sig = (fm.kind, fm.src, fm.dst, fm.card_id)

            # Heavily penalize returning to an already-visited state (prevents ping-pong loops).
            if child.zhash in avoid and not child.is_won:
                imm_score -= 500.0
                risk += 500.0
                reason = "Revisiting previous board state (loop penalty)"
            # Map future move sets ONLY on tableau-to-tableau shuffles (pulling a card
            # from Waste or advancing a foundation permanently changes the deck and breaks loops).
            elif avoid and fm.kind == 0 and not fm.reveals_hidden:
                if self._predicts_future_loop(child, avoid | {state.zhash}, max_plies=3):
                    imm_score -= 350.0
                    risk += 350.0
                    reason = "Future move set maps back into a loop"
            # When escaping a loop context, explicitly favor novel PRODUCTIVE board moves.
            # Never boost pointless sideways tableau shuffles just because (src, dst) wasn't tried yet.
            elif (
                (avoid or played)
                and fm.kind in (0, 1, 2, 3)
                and move_sig not in played
                and (fm.kind != 0 or fm.reveals_hidden or imm_score >= 48.0)
            ):
                imm_score += 24.0
                reason = f"{reason} (novel move)"

            candidate_info.append((fm, imm_score, reason, risk, child, child_eval))

        candidate_info.sort(key=lambda item: (item[1] * 0.45 + item[5] * 0.55), reverse=True)
        ev_ms = (time.perf_counter() - ev_start) * 1000.0

        # Stage 3: Adaptive anytime iterative-deepening lookahead search
        sr_start = time.perf_counter()
        # Bounded depth-aware transposition table: zhash -> (best_depth_left, score)
        max_tt_entries = 50000
        transposition: dict[int, tuple[int, float]] = {
            state.zhash: (0, evaluate_fast_state(state, self.weights))
        }
        lookahead_scores: dict[int, float] = {i: item[5] for i, item in enumerate(candidate_info)}
        states_searched = len(candidate_info)
        duplicates = 0
        total_branching = len(legal)
        branch_samples = 1
        max_depth = 1
        term_reason = "depth_limit"

        # Adaptive candidate focus: deeper search on top candidates, light check on tail.
        n_cands = len(candidate_info)
        branch_budget = min(n_cands, 6 if n_cands > 4 else n_cands)

        for depth in range(2, 10):
            if time.perf_counter() >= search_deadline:
                term_reason = "deadline"
                break
            max_depth = depth

            for ci in range(branch_budget):
                if time.perf_counter() >= search_deadline:
                    term_reason = "deadline"
                    break
                _, _, _, _, child, _ = candidate_info[ci]
                if child.is_won:
                    lookahead_scores[ci] = 100000.0
                    term_reason = "winning_line_found"
                    break

                # Active recursion path prevents any circular move sequence inside search.
                active_path: set[int] = {state.zhash, child.zhash}
                best_val, searched_sub, dup_sub, b_sum, b_cnt = self._depth_limited_best(
                    child,
                    depth - 1,
                    search_deadline,
                    transposition,
                    active_path,
                    max_tt_entries=max_tt_entries,
                    beam_limit=3 if n_cands > 5 else 4,
                )
                states_searched += searched_sub
                duplicates += dup_sub
                total_branching += b_sum
                branch_samples += b_cnt
                if best_val > lookahead_scores[ci]:
                    lookahead_scores[ci] = best_val

            if term_reason in ("deadline", "winning_line_found"):
                break

        sr_ms = (time.perf_counter() - sr_start) * 1000.0

        # Build final ranked candidates list
        scored_rows: list[tuple[float, FastMove, float, float, float, str]] = []
        for ci, (fm, imm, reason, risk, _child, _ceval) in enumerate(candidate_info):
            lk = lookahead_scores[ci]
            # Blend immediate strategic move quality with deep lookahead value;
            # ensures productive board moves decisively beat speculative stock draws.
            combined = imm * 0.60 + lk * 0.06 - risk * 0.50
            scored_rows.append((combined, fm, imm, lk, risk, reason))

        scored_rows.sort(key=lambda r: r[0], reverse=True)
        conf = compute_confidence(state, max_depth, states_searched)

        ranked: list[RankedCandidate] = []
        for rank_idx, (combined, fm, imm, lk, risk, reason) in enumerate(scored_rows[:top_k], start=1):
            mv = fast_move_to_move(state, fm, game_state=game_state)
            ranked.append(
                RankedCandidate(
                    rank=rank_idx,
                    move=fm,
                    move_str=mv.describe(),
                    score=combined,
                    immediate_score=imm,
                    lookahead_score=lk,
                    risk_penalty=risk,
                    confidence=conf if rank_idx == 1 else max(0.05, conf - 0.04 * (rank_idx - 1)),
                    reason=reason,
                )
            )

        best_fm = ranked[0].move
        best_mv = fast_move_to_move(state, best_fm, game_state=game_state)
        total_ms = (time.perf_counter() - total_start) * 1000.0 + pre_elapsed_update_ms

        result = DecisionResult(
            state_id=f"{state.zhash:016x}",
            legal_moves=len(legal),
            candidates_evaluated=len(candidate_info),
            search_states=states_searched,
            unique_states=len(transposition),
            duplicates_rejected=duplicates,
            search_depth=max_depth,
            avg_branching_factor=(total_branching / max(1, branch_samples)),
            decision_time_ms=total_ms,
            stage_timings_ms={
                "state_update": pre_elapsed_update_ms,
                "move_gen": mg_ms,
                "eval": ev_ms,
                "search": sr_ms,
            },
            termination_reason=term_reason,
            ranked_moves=ranked,
            selected_move=best_mv,
            selected_fast_move=best_fm,
        )

        if self.decision_log_path is not None:
            self._append_log(result)

        return result

    def _depth_limited_best(
        self,
        state: FastState,
        depth_left: int,
        deadline: float,
        transposition: dict[int, tuple[int, float]],
        active_path: set[int],
        max_tt_entries: int = 50000,
        beam_limit: int = 3,
    ) -> tuple[float, int, int, int, int]:
        """Cycle-safe beam-pruned depth-limited lookahead with bounded transposition table."""
        if state.is_won:
            return 100000.0, 1, 0, 0, 0
        if depth_left <= 0 or time.perf_counter() >= deadline:
            return evaluate_fast_state(state, self.weights), 1, 0, 0, 0

        moves = generate_fast_moves(state, allow_foundation_rollback=False)
        if not moves:
            return evaluate_fast_state(state, self.weights), 1, 0, 0, 1

        scored_children: list[tuple[float, FastState]] = []
        dups = 0
        for fm in moves:
            if fm.kind == 6 and state.stock_passes >= self.max_stock_recycles:
                continue
            nxt = apply_fast_move(state, fm)
            # Active-path cycle check prevents circular recursion completely.
            if nxt.zhash in active_path:
                dups += 1
                continue
            cached = transposition.get(nxt.zhash)
            if cached is not None:
                c_depth, c_score = cached
                if c_depth >= depth_left:
                    dups += 1
                    continue
                scored_children.append((c_score, nxt))
                continue
            sc = evaluate_fast_state(nxt, self.weights)
            if len(transposition) < max_tt_entries:
                transposition[nxt.zhash] = (depth_left, sc)
            scored_children.append((sc, nxt))

        if not scored_children:
            return evaluate_fast_state(state, self.weights), 1, dups, len(moves), 1

        scored_children.sort(key=lambda item: item[0], reverse=True)
        best = scored_children[0][0]
        searched = 1 + len(scored_children)
        b_sum = len(moves)
        b_cnt = 1

        for _, child in scored_children[:beam_limit]:
            if time.perf_counter() >= deadline:
                break
            active_path.add(child.zhash)
            try:
                val, s2, d2, bs2, bc2 = self._depth_limited_best(
                    child,
                    depth_left - 1,
                    deadline,
                    transposition,
                    active_path,
                    max_tt_entries=max_tt_entries,
                    beam_limit=max(2, beam_limit - 1),
                )
            finally:
                active_path.discard(child.zhash)
            searched += s2
            dups += d2
            b_sum += bs2
            b_cnt += bc2
            if val > best:
                best = val

        return best, searched, dups, b_sum, b_cnt

    def _append_log(self, result: DecisionResult) -> None:
        try:
            self.decision_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.decision_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(result.to_dict()) + "\n")
        except Exception:
            pass
