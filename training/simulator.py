"""Strictly observation-consistent Klondike simulator & incremental RL training loop.

ANTI-CLAIRVOYANCE ARCHITECTURE:
`SimulatedKlondikeEnv` owns `truth_state` privately. The planning agent ONLY ever
receives `observed_state`, where every unseen face-down card is masked as `UNKNOWN_DOWN`.
Previously exposed cards (e.g. Waste cards seen before a recycle) remain remembered
in `known_mask` just like a real player with perfect memory of seen cards.

Every episode recorded from this module is strictly tagged `source='simulation'` in SQLite
and NEVER conflated with real Windows 7 Solitaire GUI episodes (`source='real_gui'`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from decision_engine.strategic_evaluator import analyze_foundation_dependency
from decision_engine.strategic_planner import StrategicPlanner, compute_shaping_reward
from engine.fast_state import (
    CARD_BIT,
    FACE_DOWN_OFFSET,
    MV_DRAW,
    MV_RECYCLE,
    MV_T2F,
    MV_W2F,
    UNKNOWN_DOWN,
    FastMove,
    FastState,
    apply_fast_move,
    code_cid,
    code_is_face_up,
    compute_zhash,
    from_game_state,
)
from engine.game_state import GameState
from learning.models import DEFAULT_MODELS_DIR, ModelBundle, ModelTrainer
from memory.database import MemoryDB


class SimulatedKlondikeEnv:
    """Partially observable Klondike environment mirroring real Win7 Solitaire rules."""

    def __init__(self, seed: int, draw_mode: int = 1) -> None:
        self.seed = seed
        self.draw_mode = draw_mode
        gs = GameState.deal_random(seed=seed, draw_mode=draw_mode, hide_unseen=False)
        self._truth: FastState = from_game_state(gs)
        # Only initially face-up tableau cards are observable at move 0!
        known = 0
        for col in self._truth.tableau:
            if col and code_is_face_up(col[-1]):
                cid = code_cid(col[-1])
                if cid >= 0:
                    known |= CARD_BIT[cid]
        self._known_mask: int = known

    @property
    def truth_is_won(self) -> bool:
        return self._truth.is_won

    @property
    def truth_foundation_count(self) -> int:
        return self._truth.foundation_count

    @property
    def truth_hidden_count(self) -> int:
        return self._truth.hidden_tableau_count

    def observe(self) -> FastState:
        """Returns a strictly masked FastState exposing ONLY known/revealed cards."""
        km = self._known_mask

        def mask_code(code: int) -> int:
            cid = code_cid(code)
            if cid < 0:
                return code
            if km & CARD_BIT[cid]:
                return code
            return UNKNOWN_DOWN if not code_is_face_up(code) else code

        stock = tuple(mask_code(c) for c in self._truth.stock)
        waste = tuple(mask_code(c) for c in self._truth.waste)
        tableau = tuple(tuple(mask_code(c) for c in col) for col in self._truth.tableau)
        zh = compute_zhash(stock, waste, tableau, self._truth.foundations, self.draw_mode, 0)
        return FastState(
            stock=stock,
            waste=waste,
            tableau=tableau,
            foundations=self._truth.foundations,
            draw_mode=self.draw_mode,
            stock_passes=self._truth.stock_passes,
            known_mask=km,
            zhash=zh,
        )

    def step(self, move: FastMove) -> tuple[FastState, bool, bool]:
        """Executes `move` on hidden truth state, reveals newly exposed cards, returns (obs, won, revealed)."""
        prev_hidden = self._truth.hidden_tableau_count
        self._truth = apply_fast_move(self._truth, move)
        # Update observable known_mask for every card that is now face-up!
        for col in self._truth.tableau:
            for c in col:
                if code_is_face_up(c):
                    cid = code_cid(c)
                    if cid >= 0:
                        self._known_mask |= CARD_BIT[cid]
        for c in self._truth.waste:
            if code_is_face_up(c):
                cid = code_cid(c)
                if cid >= 0:
                    self._known_mask |= CARD_BIT[cid]
        for s in range(4):
            for r in range(1, self._truth.foundations[s] + 1):
                self._known_mask |= CARD_BIT[s * 13 + r - 1]
        revealed_new = self._truth.hidden_tableau_count < prev_hidden
        return self.observe(), self._truth.is_won, revealed_new


@dataclass
class EpisodeSummary:
    game_id: str
    seed: int
    draw_mode: int
    source: str
    status: str  # WON | NATURAL_LOSS | STALLED | ACTION_LIMIT
    won: bool
    moves: int
    foundation_final: int
    hidden_revealed: int
    foundation_dep_conflicts: int
    repeated_moves: int
    latencies_ms: list[float] = field(default_factory=list)
    total_sims: int = 0
    model_version: str = "v0_heuristic"
    termination_reason: str = ""


def play_simulated_episode(
    seed: int,
    draw_mode: int,
    planner: StrategicPlanner,
    db: MemoryDB | None = None,
    max_moves: int = 220,
    max_no_progress_draws: int = 32,
    record_decisions: bool = False,
) -> EpisodeSummary:
    """Plays one complete partially observable game deal and saves experience to SQLite."""
    env = SimulatedKlondikeEnv(seed=seed, draw_mode=draw_mode)
    planner.reset_game()
    obs = env.observe()
    init_hidden = obs.hidden_tableau_count
    init_hash = f"{obs.zhash:016x}"
    game_id = f"sim_d{draw_mode}_s{seed}_{int(time.time() * 1000)}"
    if db is not None:
        db.start_game(
            source="simulation",
            draw_mode=draw_mode,
            model_version=planner.model_version,
            initial_state_hash=init_hash,
            game_id=game_id,
        )

    visited_counts: dict[int, int] = {obs.zhash: 1}
    visited_set: set[int] = {obs.zhash}
    draws_no_progress = 0
    status = "ACTION_LIMIT"
    reason = f"Reached max_moves={max_moves}"
    moves_taken = 0
    dep_conflicts = 0
    repeated_moves = 0
    latencies: list[float] = []
    total_sims = 0
    experiences: list[dict[str, Any]] = []
    patterns: list[tuple[str, str]] = []
    won = False

    for step_i in range(max_moves):
        if env.truth_is_won:
            won = True
            status = "WON"
            reason = "All 4 foundations reached King."
            break

        dec = planner.plan_fast(obs, avoid_hashes=visited_set, seed=seed * 997 + step_i)
        latencies.append(dec.decision_time_ms)
        total_sims += dec.simulations
        mv = dec.selected_fast_move
        if mv is None:
            status = "NATURAL_LOSS"
            reason = "No legal moves remaining."
            break

        if mv.kind in (MV_T2F, MV_W2F) and mv.card_id >= 0:
            if not analyze_foundation_dependency(obs, mv.card_id).safe:
                dep_conflicts += 1

        prev_obs = obs
        obs, won, revealed_new = env.step(mv)
        moves_taken += 1
        planner.advance_after_verified_move(mv, obs)

        shaping = compute_shaping_reward(prev_obs, obs, mv)
        prio_boost = 0.4 if (revealed_new or mv.kind in (MV_T2F, MV_W2F)) else 0.0
        if dec.state_features and dec.candidate_action_features:
            experiences.append(dec.to_experience_dict(shaping_reward=shaping, priority_boost=prio_boost))
        if dec.pattern_sig:
            patterns.append((dec.pattern_sig, dec.action_type))

        if db is not None and record_decisions:
            db.record_decision(
                game_id=game_id,
                decision_number=moves_taken,
                state_hash=dec.state_id,
                state_features=dec.state_features,
                legal_moves=dec.legal_moves,
                ranked_candidates=[r.to_dict() for r in dec.ranked_reports],
                selected_action=dec.selected_move.describe() if dec.selected_move else "",
                action_value=dec.est_win_prob,
                estimated_win_probability=dec.est_win_prob,
                search_depth=dec.search_depth,
                nodes_explored=dec.simulations,
                decision_latency_ms=dec.decision_time_ms,
            )

        if obs.zhash in visited_set:
            repeated_moves += 1
        visited_counts[obs.zhash] = visited_counts.get(obs.zhash, 0) + 1
        visited_set.add(obs.zhash)

        made_progress = revealed_new or obs.foundation_count > prev_obs.foundation_count or mv.kind == 1
        if mv.kind in (MV_DRAW, MV_RECYCLE):
            draws_no_progress += 1
        elif made_progress:
            draws_no_progress = 0

        if won:
            status = "WON"
            reason = "All 4 foundations reached King."
            break
        if draws_no_progress >= max_no_progress_draws:
            status = "STALLED"
            reason = f"Reached {draws_no_progress} consecutive stock draws without progress."
            break
        if visited_counts[obs.zhash] >= 4:
            status = "STALLED"
            reason = f"State {obs.zhash:016x} repeated 4 times."
            break

    hidden_revealed = max(0, init_hidden - env.truth_hidden_count)
    if db is not None:
        db.finish_game(
            game_id=game_id,
            source="simulation",
            game_status=status,
            outcome=1 if won else 0,
            total_moves=moves_taken,
            foundation_final=env.truth_foundation_count,
            hidden_revealed=hidden_revealed,
            final_state_hash=f"{obs.zhash:016x}",
            termination_reason=reason,
            model_version=planner.model_version,
            experiences=experiences,
            patterns=patterns,
        )

    return EpisodeSummary(
        game_id=game_id,
        seed=seed,
        draw_mode=draw_mode,
        source="simulation",
        status=status,
        won=won,
        moves=moves_taken,
        foundation_final=env.truth_foundation_count,
        hidden_revealed=hidden_revealed,
        foundation_dep_conflicts=dep_conflicts,
        repeated_moves=repeated_moves,
        latencies_ms=latencies,
        total_sims=total_sims,
        model_version=planner.model_version,
        termination_reason=reason,
    )


def run_incremental_training(
    db: MemoryDB,
    total_games: int = 100,
    batch_size: int = 20,
    draw_mode: int = 1,
    eval_deals: int = 40,
    time_budget_ms: float = 18.0,
    models_dir: Path | None = None,
    seed_offset: int = 1000,
) -> dict[str, Any]:
    """Runs the Part 9.6 incremental training schedule with gated promotion & rollback."""
    from training.evaluator import compare_and_maybe_promote

    trainer = ModelTrainer(models_dir=models_dir or DEFAULT_MODELS_DIR)
    active_bundle: ModelBundle | None = None
    planner = StrategicPlanner(memory_db=db, model_bundle=None, time_budget_ms=time_budget_ms)
    if planner.load_active_model():
        active_bundle = planner.model_bundle

    # Fixed held-out evaluation seeds (STRICTLY disjoint from training seeds `seed_offset..`)
    eval_seeds = list(range(90000, 90000 + eval_deals))
    episodes: list[EpisodeSummary] = []
    history: list[dict[str, Any]] = []
    version_idx = len(db.list_models())

    for g in range(1, total_games + 1):
        seed = seed_offset + g
        ep = play_simulated_episode(
            seed=seed,
            draw_mode=draw_mode,
            planner=planner,
            db=db,
            max_moves=200,
            max_no_progress_draws=28,
            record_decisions=False,
        )
        episodes.append(ep)

        if g % batch_size == 0:
            version_idx += 1
            ver = f"v{version_idx}_sim_g{g}"
            exps = db.fetch_experiences(limit=4000, source="simulation")
            cand_bundle, cand_path = trainer.train_candidate(
                experiences=exps,
                version=ver,
                training_games=g,
                base_bundle=active_bundle,
                epochs=10,
                seed=42 + version_idx,
            )
            promo = compare_and_maybe_promote(
                db=db,
                baseline_bundle=active_bundle,
                candidate_bundle=cand_bundle,
                candidate_path=cand_path,
                eval_seeds=eval_seeds,
                draw_mode=draw_mode,
                time_budget_ms=time_budget_ms,
            )
            history.append(promo)
            if promo["promoted"]:
                active_bundle = cand_bundle
                planner.model_bundle = cand_bundle

    db.checkpoint()
    wins = sum(1 for e in episodes if e.won)
    return {
        "source": "simulation",
        "draw_mode": draw_mode,
        "total_games": len(episodes),
        "wins": wins,
        "win_rate": wins / max(1, len(episodes)),
        "avg_hidden_revealed": sum(e.hidden_revealed for e in episodes) / max(1, len(episodes)),
        "avg_foundation_final": sum(e.foundation_final for e in episodes) / max(1, len(episodes)),
        "status_counts": {
            st: sum(1 for e in episodes if e.status == st)
            for st in ("WON", "NATURAL_LOSS", "STALLED", "ACTION_LIMIT")
        },
        "active_model": active_bundle.version if active_bundle else "v0_heuristic",
        "promotions": history,
    }
