"""Search algorithms for Klondike Solitaire.

Implements:
- A* Search (`astar`)
- Best-First Search (`best_first`)
- Beam Search (`beam`)
- Iterative Deepening DFS (`iddfs`)
"""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field

from config.settings import SolverConfig
from engine.game_state import GameState, Move
from engine.move_generator import generate_legal_moves
from engine.rules import apply_move
from engine.state_hash import canonical_state_key
from solver.evaluator import evaluate_state, heuristic_cost_to_go
from solver.heuristics import prioritize_moves


@dataclass
class SearchResult:
    algorithm: str
    solved: bool
    guaranteed: bool
    moves: list[Move] = field(default_factory=list)
    final_state: GameState | None = None
    best_score: float = float("-inf")
    states_explored: int = 0
    duplicates_discarded: int = 0
    max_depth_reached: int = 0
    search_time_seconds: float = 0.0
    stopped_reason: str = ""

    def summary(self) -> str:
        status = "WON" if self.solved else "PARTIAL"
        return (
            f"[{self.algorithm}] {status} (guaranteed={self.guaranteed}) | "
            f"moves={len(self.moves)} | explored={self.states_explored} | "
            f"dups={self.duplicates_discarded} | max_depth={self.max_depth_reached} | "
            f"score={self.best_score:.1f} | time={self.search_time_seconds:.3f}s | "
            f"reason={self.stopped_reason}"
        )


def _should_mark_guaranteed(state: GameState, solved: bool) -> bool:
    return solved and not state.has_unknown_cards


def solve_best_first(
    initial: GameState,
    config: SolverConfig | None = None,
) -> SearchResult:
    cfg = config or SolverConfig()
    start_time = time.perf_counter()
    counter = itertools.count()

    visited: set[tuple] = {canonical_state_key(initial)}
    init_score = evaluate_state(initial)
    heap: list[tuple[float, int, GameState, list[Move]]] = [(-init_score, next(counter), initial, [])]

    best_state = initial
    best_path: list[Move] = []
    best_score = init_score
    explored = 0
    dups = 0
    max_depth = 0
    stopped = "exhausted"

    while heap:
        if explored >= cfg.max_states:
            stopped = "max_states"
            break
        if time.perf_counter() - start_time >= cfg.max_time_seconds:
            stopped = "timeout"
            break

        _, _, state, path = heapq.heappop(heap)
        explored += 1
        depth = len(path)
        if depth > max_depth:
            max_depth = depth

        if state.is_won:
            return SearchResult(
                algorithm="best_first",
                solved=True,
                guaranteed=_should_mark_guaranteed(initial, True),
                moves=path,
                final_state=state,
                best_score=evaluate_state(state),
                states_explored=explored,
                duplicates_discarded=dups,
                max_depth_reached=max_depth,
                search_time_seconds=time.perf_counter() - start_time,
                stopped_reason="solved",
            )

        legal = prioritize_moves(
            state,
            generate_legal_moves(state, allow_foundation_rollback=cfg.allow_foundation_rollback),
        )
        for move in legal:
            if move.kind == "recycle_stock" and state.stock_passes >= cfg.max_stock_recycles:
                continue
            nxt = apply_move(state, move)
            key = canonical_state_key(nxt)
            if key in visited:
                dups += 1
                continue
            visited.add(key)

            nxt_score = evaluate_state(nxt)
            nxt_path = path + [move]
            if nxt_score > best_score:
                best_score = nxt_score
                best_state = nxt
                best_path = nxt_path

            heapq.heappush(heap, (-nxt_score, next(counter), nxt, nxt_path))

    return SearchResult(
        algorithm="best_first",
        solved=best_state.is_won,
        guaranteed=_should_mark_guaranteed(initial, best_state.is_won),
        moves=best_path,
        final_state=best_state,
        best_score=best_score,
        states_explored=explored,
        duplicates_discarded=dups,
        max_depth_reached=max_depth,
        search_time_seconds=time.perf_counter() - start_time,
        stopped_reason=stopped,
    )


def solve_astar(
    initial: GameState,
    config: SolverConfig | None = None,
    heuristic_weight: float = 2.2,
) -> SearchResult:
    """Weighted A* Search balancing path depth `g(n)` and heuristic `h(n)`."""
    cfg = config or SolverConfig()
    start_time = time.perf_counter()
    counter = itertools.count()

    init_key = canonical_state_key(initial)
    best_g: dict[tuple, int] = {init_key: 0}
    init_eval = evaluate_state(initial)
    init_f = heuristic_weight * heuristic_cost_to_go(initial) - init_eval * 0.01

    heap: list[tuple[float, int, int, GameState, list[Move]]] = [
        (init_f, 0, next(counter), initial, [])
    ]

    best_state = initial
    best_path: list[Move] = []
    best_score = init_eval
    explored = 0
    dups = 0
    max_depth = 0
    stopped = "exhausted"

    while heap:
        if explored >= cfg.max_states:
            stopped = "max_states"
            break
        if time.perf_counter() - start_time >= cfg.max_time_seconds:
            stopped = "timeout"
            break

        _, g, _, state, path = heapq.heappop(heap)
        explored += 1
        if g > max_depth:
            max_depth = g

        if state.is_won:
            return SearchResult(
                algorithm="astar",
                solved=True,
                guaranteed=_should_mark_guaranteed(initial, True),
                moves=path,
                final_state=state,
                best_score=evaluate_state(state),
                states_explored=explored,
                duplicates_discarded=dups,
                max_depth_reached=max_depth,
                search_time_seconds=time.perf_counter() - start_time,
                stopped_reason="solved",
            )

        legal = prioritize_moves(
            state,
            generate_legal_moves(state, allow_foundation_rollback=cfg.allow_foundation_rollback),
        )
        for move in legal:
            if move.kind == "recycle_stock" and state.stock_passes >= cfg.max_stock_recycles:
                continue
            nxt = apply_move(state, move)
            nxt_g = g + 1
            key = canonical_state_key(nxt)
            prev_g = best_g.get(key)
            if prev_g is not None and prev_g <= nxt_g:
                dups += 1
                continue
            best_g[key] = nxt_g

            nxt_eval = evaluate_state(nxt)
            nxt_path = path + [move]
            if nxt_eval > best_score:
                best_score = nxt_eval
                best_state = nxt
                best_path = nxt_path

            h = heuristic_cost_to_go(nxt)
            f = nxt_g + heuristic_weight * h - nxt_eval * 0.015
            heapq.heappush(heap, (f, nxt_g, next(counter), nxt, nxt_path))

    return SearchResult(
        algorithm="astar",
        solved=best_state.is_won,
        guaranteed=_should_mark_guaranteed(initial, best_state.is_won),
        moves=best_path,
        final_state=best_state,
        best_score=best_score,
        states_explored=explored,
        duplicates_discarded=dups,
        max_depth_reached=max_depth,
        search_time_seconds=time.perf_counter() - start_time,
        stopped_reason=stopped,
    )


def solve_beam(
    initial: GameState,
    config: SolverConfig | None = None,
) -> SearchResult:
    cfg = config or SolverConfig()
    start_time = time.perf_counter()

    visited: set[tuple] = {canonical_state_key(initial)}
    init_score = evaluate_state(initial)
    beam: list[tuple[float, GameState, list[Move]]] = [(init_score, initial, [])]

    best_state = initial
    best_path: list[Move] = []
    best_score = init_score
    explored = 0
    dups = 0
    max_depth = 0
    stopped = "exhausted"

    while beam:
        if explored >= cfg.max_states:
            stopped = "max_states"
            break
        if time.perf_counter() - start_time >= cfg.max_time_seconds:
            stopped = "timeout"
            break

        next_beam: list[tuple[float, GameState, list[Move]]] = []
        for _, state, path in beam:
            explored += 1
            depth = len(path)
            if depth > max_depth:
                max_depth = depth

            if state.is_won:
                return SearchResult(
                    algorithm="beam",
                    solved=True,
                    guaranteed=_should_mark_guaranteed(initial, True),
                    moves=path,
                    final_state=state,
                    best_score=evaluate_state(state),
                    states_explored=explored,
                    duplicates_discarded=dups,
                    max_depth_reached=max_depth,
                    search_time_seconds=time.perf_counter() - start_time,
                    stopped_reason="solved",
                )

            legal = prioritize_moves(
                state,
                generate_legal_moves(state, allow_foundation_rollback=cfg.allow_foundation_rollback),
            )
            for move in legal:
                if move.kind == "recycle_stock" and state.stock_passes >= cfg.max_stock_recycles:
                    continue
                nxt = apply_move(state, move)
                key = canonical_state_key(nxt)
                if key in visited:
                    dups += 1
                    continue
                visited.add(key)
                sc = evaluate_state(nxt)
                nxt_path = path + [move]
                if sc > best_score:
                    best_score = sc
                    best_state = nxt
                    best_path = nxt_path
                next_beam.append((sc, nxt, nxt_path))

            if explored >= cfg.max_states or time.perf_counter() - start_time >= cfg.max_time_seconds:
                break

        next_beam.sort(key=lambda item: item[0], reverse=True)
        beam = next_beam[: cfg.beam_width]

    return SearchResult(
        algorithm="beam",
        solved=best_state.is_won,
        guaranteed=_should_mark_guaranteed(initial, best_state.is_won),
        moves=best_path,
        final_state=best_state,
        best_score=best_score,
        states_explored=explored,
        duplicates_discarded=dups,
        max_depth_reached=max_depth,
        search_time_seconds=time.perf_counter() - start_time,
        stopped_reason=stopped,
    )


def solve_iddfs(
    initial: GameState,
    config: SolverConfig | None = None,
) -> SearchResult:
    cfg = config or SolverConfig()
    start_time = time.perf_counter()

    best_state = initial
    best_path: list[Move] = []
    best_score = evaluate_state(initial)
    explored = 0
    dups = 0
    max_depth_reached = 0
    stopped = "max_depth"

    for limit in range(1, cfg.iddfs_max_depth + 1):
        if explored >= cfg.max_states:
            stopped = "max_states"
            break
        if time.perf_counter() - start_time >= cfg.max_time_seconds:
            stopped = "timeout"
            break

        visited_depth: dict[tuple, int] = {canonical_state_key(initial): 0}
        stack: list[tuple[GameState, list[Move]]] = [(initial, [])]

        while stack:
            if explored >= cfg.max_states:
                stopped = "max_states"
                break
            if time.perf_counter() - start_time >= cfg.max_time_seconds:
                stopped = "timeout"
                break

            state, path = stack.pop()
            explored += 1
            depth = len(path)
            if depth > max_depth_reached:
                max_depth_reached = depth

            if state.is_won:
                return SearchResult(
                    algorithm="iddfs",
                    solved=True,
                    guaranteed=_should_mark_guaranteed(initial, True),
                    moves=path,
                    final_state=state,
                    best_score=evaluate_state(state),
                    states_explored=explored,
                    duplicates_discarded=dups,
                    max_depth_reached=max_depth_reached,
                    search_time_seconds=time.perf_counter() - start_time,
                    stopped_reason="solved",
                )

            if depth >= limit:
                continue

            legal = prioritize_moves(
                state,
                generate_legal_moves(state, allow_foundation_rollback=cfg.allow_foundation_rollback),
            )
            # Push in reverse order so highest priority is popped first
            for move in reversed(legal):
                if move.kind == "recycle_stock" and state.stock_passes >= cfg.max_stock_recycles:
                    continue
                nxt = apply_move(state, move)
                nxt_depth = depth + 1
                key = canonical_state_key(nxt)
                prev = visited_depth.get(key)
                if prev is not None and prev <= nxt_depth:
                    dups += 1
                    continue
                visited_depth[key] = nxt_depth

                nxt_path = path + [move]
                sc = evaluate_state(nxt)
                if sc > best_score:
                    best_score = sc
                    best_state = nxt
                    best_path = nxt_path

                stack.append((nxt, nxt_path))

    return SearchResult(
        algorithm="iddfs",
        solved=best_state.is_won,
        guaranteed=_should_mark_guaranteed(initial, best_state.is_won),
        moves=best_path,
        final_state=best_state,
        best_score=best_score,
        states_explored=explored,
        duplicates_discarded=dups,
        max_depth_reached=max_depth_reached,
        search_time_seconds=time.perf_counter() - start_time,
        stopped_reason=stopped,
    )


ALGORITHMS = {
    "astar": solve_astar,
    "best_first": solve_best_first,
    "beam": solve_beam,
    "iddfs": solve_iddfs,
}


def run_search(
    state: GameState,
    algorithm: str | None = None,
    config: SolverConfig | None = None,
) -> SearchResult:
    cfg = config or SolverConfig()
    algo = algorithm or cfg.default_algorithm
    if algo not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algo!r}. Available: {list(ALGORITHMS)}")
    return ALGORITHMS[algo](state, cfg)


def benchmark_algorithms(
    state: GameState,
    config: SolverConfig | None = None,
) -> list[SearchResult]:
    cfg = config or SolverConfig()
    return [fn(state, cfg) for fn in ALGORITHMS.values()]
