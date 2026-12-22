"""Headless self-play benchmark suite for the <100ms AnytimeEngine."""

from __future__ import annotations

import math
import time
import tracemalloc
from dataclasses import dataclass

from engine.fast_state import apply_fast_move, from_game_state
from engine.game_state import GameState
from solver.anytime_engine import AnytimeEngine, LatencyBudget
from solver.strategy import StrategyWeights


@dataclass
class BenchmarkSummary:
    deals_played: int
    wins: int
    win_rate_pct: float
    avg_moves: float
    avg_decision_ms: float
    p95_decision_ms: float
    avg_states_explored: float
    peak_memory_kb: float
    total_elapsed_s: float

    def summary(self) -> str:
        return (
            f"Deals: {self.deals_played} | Wins: {self.wins} ({self.win_rate_pct:.1f}%) | "
            f"Avg moves: {self.avg_moves:.1f} | Avg latency: {self.avg_decision_ms:.2f}ms | "
            f"P95 latency: {self.p95_decision_ms:.2f}ms | Avg states: {self.avg_states_explored:.0f} | "
            f"Peak mem: {self.peak_memory_kb:.1f}KB | Elapsed: {self.total_elapsed_s:.2f}s"
        )


def run_benchmark(
    num_deals: int = 10,
    draw_mode: int = 1,
    max_moves_per_deal: int = 200,
    search_budget_ms: float = 25.0,
    weights: StrategyWeights | None = None,
) -> BenchmarkSummary:
    tracemalloc.start()
    t_start = time.perf_counter()

    budget = LatencyBudget(search_ms=search_budget_ms, eval_ms=5.0)
    engine = AnytimeEngine(budget=budget, weights=weights)

    wins = 0
    move_counts: list[int] = []
    decision_times: list[float] = []
    states_list: list[int] = []

    for seed in range(num_deals):
        gs = GameState.deal_random(seed=seed, draw_mode=draw_mode, hide_unseen=False)
        fs = from_game_state(gs)
        seen_hashes: dict[int, int] = {}
        moves = 0

        for _ in range(max_moves_per_deal):
            if fs.is_won:
                wins += 1
                break
            seen_hashes[fs.zhash] = seen_hashes.get(fs.zhash, 0) + 1
            if seen_hashes[fs.zhash] >= 4:
                break
            dec = engine.decide(fs, top_k=5, avoid_hashes=set(seen_hashes.keys()))
            decision_times.append(dec.decision_time_ms)
            states_list.append(dec.search_states)
            if dec.selected_fast_move is None:
                break
            fs = apply_fast_move(fs, dec.selected_fast_move)
            moves += 1

        move_counts.append(moves)

    elapsed = time.perf_counter() - t_start
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    sorted_times = sorted(decision_times)
    p95_idx = min(len(sorted_times) - 1, int(math.ceil(len(sorted_times) * 0.95)) - 1) if sorted_times else 0
    p95 = sorted_times[p95_idx] if sorted_times else 0.0

    return BenchmarkSummary(
        deals_played=num_deals,
        wins=wins,
        win_rate_pct=(wins / max(1, num_deals)) * 100.0,
        avg_moves=sum(move_counts) / max(1, len(move_counts)),
        avg_decision_ms=sum(decision_times) / max(1, len(decision_times)),
        p95_decision_ms=p95,
        avg_states_explored=sum(states_list) / max(1, len(states_list)),
        peak_memory_kb=peak_bytes / 1024.0,
        total_elapsed_s=elapsed,
    )
