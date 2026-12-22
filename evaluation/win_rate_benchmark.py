"""Offline win-rate & strategy comparison benchmark across Draw-1 and Draw-3 deals."""

from __future__ import annotations

import time
from dataclasses import dataclass

from decision_engine.strategic_evaluator import multistage_evaluate
from decision_engine.uct_search import nested_rollout_choose, run_uct_search
from engine.fast_state import (
    MV_T2F,
    MV_W2F,
    FastState,
    apply_fast_move,
    from_game_state,
    generate_fast_moves,
)
from engine.game_state import GameState


@dataclass
class StrategyBenchmarkResult:
    strategy: str
    draw_mode: int
    deals: int
    wins: int
    avg_moves: float
    avg_hidden_revealed: float
    avg_decision_ms: float
    dead_ends: int

    def summary(self) -> str:
        rate = (self.wins / max(1, self.deals)) * 100.0
        return (
            f"[{self.strategy:18s} | Draw-{self.draw_mode}] "
            f"Win={self.wins}/{self.deals} ({rate:5.1f}%) | "
            f"AvgMoves={self.avg_moves:5.1f} | Revealed={self.avg_hidden_revealed:4.1f} | "
            f"AvgMs={self.avg_decision_ms:5.2f}ms | DeadEnds={self.dead_ends}"
        )


def _greedy_choose(state: FastState, prioritize_hidden: bool = True):
    moves = generate_fast_moves(state, allow_foundation_rollback=False)
    if not moves:
        return None

    def key(mv):
        bonus = 0.0
        if prioritize_hidden and mv.reveals_hidden:
            bonus += 150.0
        if mv.kind in (MV_T2F, MV_W2F):
            bonus += 80.0
        return multistage_evaluate(apply_fast_move(state, mv)) + bonus

    return max(moves, key=key)


def benchmark_strategy(
    strategy: str,
    num_deals: int = 8,
    draw_mode: int = 1,
    max_moves: int = 180,
) -> StrategyBenchmarkResult:
    wins = 0
    dead_ends = 0
    total_moves = 0
    total_revealed = 0
    decision_times: list[float] = []

    for seed in range(num_deals):
        gs = GameState.deal_random(seed=seed, draw_mode=draw_mode, hide_unseen=False)
        fs = from_game_state(gs)
        init_hidden = fs.hidden_tableau_count
        seen: dict[int, int] = {}

        for _ in range(max_moves):
            if fs.is_won:
                wins += 1
                break
            seen[fs.zhash] = seen.get(fs.zhash, 0) + 1
            if seen[fs.zhash] >= 3:
                dead_ends += 1
                break

            t0 = time.perf_counter()
            if strategy == "greedy":
                mv = _greedy_choose(fs, prioritize_hidden=False)
            elif strategy == "greedy_hidden":
                mv = _greedy_choose(fs, prioritize_hidden=True)
            elif strategy == "nested_rollout":
                mv, _ = nested_rollout_choose(fs, rollouts_per_move=2, depth=10, seed=seed)
            elif strategy == "uct":
                _, reports, _ = run_uct_search(fs, time_budget_ms=15.0, max_rollout_depth=12, seed=seed)
                mv = reports[0].move if reports else None
            else:
                raise ValueError(f"Unknown strategy: {strategy}")
            decision_times.append((time.perf_counter() - t0) * 1000.0)

            if mv is None:
                dead_ends += 1
                break
            fs = apply_fast_move(fs, mv)
            total_moves += 1

        total_revealed += max(0, init_hidden - fs.hidden_tableau_count)

    return StrategyBenchmarkResult(
        strategy=strategy,
        draw_mode=draw_mode,
        deals=num_deals,
        wins=wins,
        avg_moves=total_moves / max(1, num_deals),
        avg_hidden_revealed=total_revealed / max(1, num_deals),
        avg_decision_ms=sum(decision_times) / max(1, len(decision_times)),
        dead_ends=dead_ends,
    )
