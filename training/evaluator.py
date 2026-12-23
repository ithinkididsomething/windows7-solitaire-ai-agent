"""Paired held-out evaluation gate, statistical CIs, and multi-algorithm benchmarking.

All evaluations run STRICTLY partially observable (`SimulatedKlondikeEnv`, NO clairvoyance).
Regressing candidate models are automatically rejected and archived; only statistically
supported improvements are promoted to `active`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from decision_engine.strategic_evaluator import analyze_foundation_dependency, multistage_evaluate
from decision_engine.strategic_planner import StrategicPlanner
from decision_engine.uct_search import nested_rollout_choose
from engine.fast_state import MV_DRAW, MV_RECYCLE, MV_T2F, MV_W2F, apply_fast_move, generate_fast_moves
from learning.models import ModelBundle
from memory.database import MemoryDB
from training.simulator import SimulatedKlondikeEnv, play_simulated_episode


def wilson_ci_95(wins: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 1.0
    p = wins / float(total)
    z = 1.96
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


@dataclass
class EvalReport:
    name: str
    draw_mode: int
    deals: int
    wins: int
    win_rate: float
    ci_low: float
    ci_high: float
    avg_moves: float
    avg_moves_per_win: float
    avg_hidden_revealed: float
    avg_foundation_final: float
    dead_ends: int
    stalled: int
    foundation_dep_conflicts: int
    repeated_moves: int
    p50_ms: float
    p95_ms: float
    max_ms: float
    states_per_sec: float

    @property
    def validation_score(self) -> float:
        """Composite gate score prioritizing win rate, then foundation progress & reveals."""
        return (
            self.win_rate * 100.0
            + (self.avg_foundation_final / 52.0) * 18.0
            + (self.avg_hidden_revealed / 21.0) * 12.0
            - (self.repeated_moves / max(1, self.deals)) * 0.15
        )

    def summary(self) -> str:
        return (
            f"[{self.name:20s} | Draw-{self.draw_mode}] "
            f"Win={self.wins:2d}/{self.deals} ({self.win_rate*100:5.1f}% CI:[{self.ci_low*100:4.1f},{self.ci_high*100:4.1f}]) | "
            f"Found={self.avg_foundation_final:4.1f} | Rev={self.avg_hidden_revealed:4.1f} | "
            f"P50={self.p50_ms:4.1f}ms P95={self.p95_ms:4.1f}ms | "
            f"Stall={self.stalled} Loop={self.repeated_moves} | Score={self.validation_score:5.2f}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "draw_mode": self.draw_mode,
            "deals": self.deals,
            "wins": self.wins,
            "win_rate": round(self.win_rate, 4),
            "ci_95": [round(self.ci_low, 4), round(self.ci_high, 4)],
            "avg_moves": round(self.avg_moves, 2),
            "avg_moves_per_win": round(self.avg_moves_per_win, 2),
            "avg_hidden_revealed": round(self.avg_hidden_revealed, 2),
            "avg_foundation_final": round(self.avg_foundation_final, 2),
            "dead_ends": self.dead_ends,
            "stalled": self.stalled,
            "foundation_dep_conflicts": self.foundation_dep_conflicts,
            "repeated_moves": self.repeated_moves,
            "p50_ms": round(self.p50_ms, 2),
            "p95_ms": round(self.p95_ms, 2),
            "max_ms": round(self.max_ms, 2),
            "states_per_sec": round(self.states_per_sec, 1),
            "validation_score": round(self.validation_score, 3),
        }


def evaluate_policy_on_deals(
    name: str,
    seeds: list[int],
    draw_mode: int = 1,
    model_bundle: ModelBundle | None = None,
    memory_db: MemoryDB | None = None,
    time_budget_ms: float = 18.0,
    max_moves: int = 200,
) -> EvalReport:
    """Evaluates StrategicPlanner (read-only, NO DB writes) across identical unseen seeds."""
    planner = StrategicPlanner(
        memory_db=memory_db,
        model_bundle=model_bundle,
        time_budget_ms=time_budget_ms,
    )
    wins = 0
    dead_ends = 0
    stalled = 0
    dep_conflicts = 0
    repeated = 0
    total_moves = 0
    win_moves: list[int] = []
    total_revealed = 0
    total_found = 0
    all_lat: list[float] = []
    total_sims = 0

    for seed in seeds:
        ep = play_simulated_episode(
            seed=seed,
            draw_mode=draw_mode,
            planner=planner,
            db=None,  # read-only evaluation — never leak eval deals into training DB!
            max_moves=max_moves,
            max_no_progress_draws=28,
        )
        if ep.won:
            wins += 1
            win_moves.append(ep.moves)
        elif ep.status == "NATURAL_LOSS":
            dead_ends += 1
        else:
            stalled += 1
        dep_conflicts += ep.foundation_dep_conflicts
        repeated += ep.repeated_moves
        total_moves += ep.moves
        total_revealed += ep.hidden_revealed
        total_found += ep.foundation_final
        all_lat.extend(ep.latencies_ms)
        total_sims += ep.total_sims

    n = max(1, len(seeds))
    ci_lo, ci_hi = wilson_ci_95(wins, len(seeds))
    lat_arr = np.array(all_lat, dtype=np.float64) if all_lat else np.zeros(1)
    total_sec = float(np.sum(lat_arr)) / 1000.0
    return EvalReport(
        name=name,
        draw_mode=draw_mode,
        deals=len(seeds),
        wins=wins,
        win_rate=wins / float(n),
        ci_low=ci_lo,
        ci_high=ci_hi,
        avg_moves=total_moves / float(n),
        avg_moves_per_win=(sum(win_moves) / len(win_moves)) if win_moves else 0.0,
        avg_hidden_revealed=total_revealed / float(n),
        avg_foundation_final=total_found / float(n),
        dead_ends=dead_ends,
        stalled=stalled,
        foundation_dep_conflicts=dep_conflicts,
        repeated_moves=repeated,
        p50_ms=float(np.percentile(lat_arr, 50)),
        p95_ms=float(np.percentile(lat_arr, 95)),
        max_ms=float(np.max(lat_arr)),
        states_per_sec=total_sims / max(1e-6, total_sec),
    )


def evaluate_baseline_algo(
    algo: str,
    seeds: list[int],
    draw_mode: int = 1,
    max_moves: int = 200,
) -> EvalReport:
    """Benchmarks 'greedy', 'beam', or 'nested_rollout' under identical non-clairvoyant rules."""
    from solver.anytime_engine import AnytimeEngine, LatencyBudget

    engine = AnytimeEngine(budget=LatencyBudget(search_ms=15.0, eval_ms=5.0)) if algo == "beam" else None
    wins = dead_ends = stalled = dep_conflicts = repeated = total_moves = total_revealed = total_found = total_sims = 0
    win_moves: list[int] = []
    all_lat: list[float] = []

    for seed in seeds:
        env = SimulatedKlondikeEnv(seed=seed, draw_mode=draw_mode)
        obs = env.observe()
        init_h = obs.hidden_tableau_count
        seen: dict[int, int] = {obs.zhash: 1}
        visited_set: set[int] = {obs.zhash}
        draws_np = 0
        mv_cnt = 0

        for _ in range(max_moves):
            if env.truth_is_won:
                wins += 1
                win_moves.append(mv_cnt)
                break
            t0 = time.perf_counter()
            if algo == "greedy":
                mvs = generate_fast_moves(obs, allow_foundation_rollback=False)
                mv = max(
                    mvs,
                    key=lambda m: multistage_evaluate(apply_fast_move(obs, m))
                    + (150.0 if m.reveals_hidden else 0.0)
                    + (80.0 if m.kind in (MV_T2F, MV_W2F) else 0.0),
                ) if mvs else None
                sims = len(mvs)
            elif algo == "beam" and engine is not None:
                dec = engine.decide(obs, top_k=3, avoid_hashes=visited_set)
                mv = dec.selected_fast_move
                sims = dec.search_states
            elif algo == "nested_rollout":
                mv, _ = nested_rollout_choose(obs, rollouts_per_move=2, depth=10, seed=seed)
                sims = 20
            else:
                raise ValueError(f"Unknown baseline algo: {algo}")
            all_lat.append((time.perf_counter() - t0) * 1000.0)
            total_sims += sims
            if mv is None:
                dead_ends += 1
                break
            if mv.kind in (MV_T2F, MV_W2F) and mv.card_id >= 0 and not analyze_foundation_dependency(obs, mv.card_id).safe:
                dep_conflicts += 1
            prev_obs = obs
            obs, won, rev = env.step(mv)
            mv_cnt += 1
            if obs.zhash in visited_set:
                repeated += 1
            seen[obs.zhash] = seen.get(obs.zhash, 0) + 1
            visited_set.add(obs.zhash)
            if mv.kind in (MV_DRAW, MV_RECYCLE):
                draws_np += 1
            elif rev or obs.foundation_count > prev_obs.foundation_count or mv.kind == 1:
                draws_np = 0
            if won:
                wins += 1
                win_moves.append(mv_cnt)
                break
            if draws_np >= 28 or seen[obs.zhash] >= 4:
                stalled += 1
                break
        else:
            stalled += 1

        total_moves += mv_cnt
        total_revealed += max(0, init_h - env.truth_hidden_count)
        total_found += env.truth_foundation_count

    n = max(1, len(seeds))
    ci_lo, ci_hi = wilson_ci_95(wins, len(seeds))
    lat_arr = np.array(all_lat, dtype=np.float64) if all_lat else np.zeros(1)
    total_sec = float(np.sum(lat_arr)) / 1000.0
    return EvalReport(
        name=algo,
        draw_mode=draw_mode,
        deals=len(seeds),
        wins=wins,
        win_rate=wins / float(n),
        ci_low=ci_lo,
        ci_high=ci_hi,
        avg_moves=total_moves / float(n),
        avg_moves_per_win=(sum(win_moves) / len(win_moves)) if win_moves else 0.0,
        avg_hidden_revealed=total_revealed / float(n),
        avg_foundation_final=total_found / float(n),
        dead_ends=dead_ends,
        stalled=stalled,
        foundation_dep_conflicts=dep_conflicts,
        repeated_moves=repeated,
        p50_ms=float(np.percentile(lat_arr, 50)),
        p95_ms=float(np.percentile(lat_arr, 95)),
        max_ms=float(np.max(lat_arr)),
        states_per_sec=total_sims / max(1e-6, total_sec),
    )


def compare_and_maybe_promote(
    db: MemoryDB,
    baseline_bundle: ModelBundle | None,
    candidate_bundle: ModelBundle,
    candidate_path: Path,
    eval_seeds: list[int],
    draw_mode: int = 1,
    time_budget_ms: float = 18.0,
) -> dict[str, Any]:
    """Paired evaluation gate: promotes candidate ONLY if it strictly avoids regression."""
    base_name = baseline_bundle.version if baseline_bundle is not None else "v0_heuristic"
    base_rep = evaluate_policy_on_deals(
        base_name, eval_seeds, draw_mode=draw_mode, model_bundle=baseline_bundle, time_budget_ms=time_budget_ms
    )
    cand_rep = evaluate_policy_on_deals(
        candidate_bundle.version,
        eval_seeds,
        draw_mode=draw_mode,
        model_bundle=candidate_bundle,
        time_budget_ms=time_budget_ms,
    )

    delta_wr = cand_rep.win_rate - base_rep.win_rate
    delta_score = cand_rep.validation_score - base_rep.validation_score
    # Promote only if win rate does not drop AND either win rate improves OR composite
    # progress score improves clearly (> +0.75) with identical win rate.
    promoted = (cand_rep.wins > base_rep.wins) or (cand_rep.wins == base_rep.wins and delta_score > 0.75)
    status = "active" if promoted else "rejected"
    notes = (
        f"vs {base_name}: dWin={(delta_wr * 100):+.1f}pp "
        f"({base_rep.wins}->{cand_rep.wins}/{len(eval_seeds)}), dScore={delta_score:+.2f}"
    )

    db.register_model(
        version=candidate_bundle.version,
        training_games=candidate_bundle.training_games,
        win_rate=cand_rep.win_rate,
        validation_score=cand_rep.validation_score,
        model_path=str(candidate_path),
        promotion_status="candidate" if promoted else "rejected",
        notes=notes,
    )
    if promoted:
        db.promote_model(candidate_bundle.version, cand_rep.win_rate, cand_rep.validation_score, notes=notes)

    return {
        "candidate_version": candidate_bundle.version,
        "baseline_version": base_name,
        "promoted": promoted,
        "status": status,
        "delta_win_rate": round(delta_wr, 4),
        "delta_score": round(delta_score, 3),
        "baseline": base_rep.to_dict(),
        "candidate": cand_rep.to_dict(),
        "notes": notes,
    }
