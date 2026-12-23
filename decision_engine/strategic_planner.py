"""Memory-driven, learning-integrated StrategicPlanner wrapping PUCT/MCTS + Tree Reuse.

Used uniformly across:
  - Live Windows 7 Solitaire GUI (`interface/gui.py`)
  - Observation-consistent simulator (`training/simulator.py`)
  - Held-out evaluation gate (`training/evaluator.py`)
  - Isolated 100-game real-GUI trainer (`training/gui_trainer.py`)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from decision_engine.decision_tree import ReusableDecisionTree
from decision_engine.strategic_evaluator import game_stage
from decision_engine.uct_search import TreeCandidateReport, compute_move_priors, run_uct_search
from engine.fast_state import (
    MV_T2F,
    MV_W2F,
    FastMove,
    FastState,
    fast_move_to_move,
    from_game_state,
    generate_fast_moves,
)
from engine.game_state import GameState, Move
from learning.features import ACTION_TYPE_NAMES, pattern_signature
from learning.models import DEFAULT_MODELS_DIR, ModelBundle
from memory.database import MemoryDB


@dataclass
class PlanDecision:
    state_id: str
    stage: str
    model_version: str
    legal_moves: int
    simulations: int
    search_depth: int
    decision_time_ms: float
    est_win_prob: float
    selected_fast_move: FastMove | None
    selected_move: Move | None
    ranked_reports: list[TreeCandidateReport]
    state_features: list[float]
    candidate_action_features: list[list[float]]
    selected_action_idx: int
    visit_stats: list[int]
    pattern_sig: str
    action_type: str
    tree_reused: bool

    def to_experience_dict(self, shaping_reward: float = 0.0, priority_boost: float = 0.0) -> dict[str, Any]:
        return {
            "state_features": self.state_features,
            "candidate_action_features": self.candidate_action_features,
            "selected_action": self.selected_action_idx,
            "visit_stats": self.visit_stats,
            "shaping_reward": shaping_reward,
            "priority_boost": priority_boost,
        }


class StrategicPlanner:
    """Connects WorkingMemory/MemoryDB, learned ModelBundle, and reusable PUCT search."""

    def __init__(
        self,
        memory_db: MemoryDB | None = None,
        model_bundle: ModelBundle | None = None,
        time_budget_ms: float = 55.0,
        exploration_c: float = 1.25,
        max_rollout_depth: int = 10,
    ) -> None:
        self.memory_db = memory_db
        self.model_bundle = model_bundle
        self.time_budget_ms = time_budget_ms
        self.exploration_c = exploration_c
        self.max_rollout_depth = max_rollout_depth
        self.tree: ReusableDecisionTree | None = None
        self._last_reused = False

        if self.model_bundle is None and self.memory_db is not None:
            self.load_active_model()

    @property
    def model_version(self) -> str:
        return self.model_bundle.version if self.model_bundle is not None else "v0_heuristic"

    def load_active_model(self) -> bool:
        if self.memory_db is None:
            return False
        active = self.memory_db.get_active_model()
        if active is None:
            return False
        mpath = Path(str(active["model_path"]))
        if not (mpath / "weights.npz").exists():
            return False
        try:
            self.model_bundle = ModelBundle.load(mpath)
            return True
        except Exception:
            return False

    def reset_game(self) -> None:
        """Clears volatile per-game tree while keeping persistent memory & learned models."""
        self.tree = None
        self._last_reused = False

    def advance_after_verified_move(self, move: FastMove, observed_state: FastState) -> bool:
        if self.tree is None:
            self._last_reused = False
            return False
        self._last_reused = self.tree.advance_root(move, observed_state)
        return self._last_reused

    def plan_fast(
        self,
        state: FastState,
        avoid_hashes: set[int] | None = None,
        seed: int = 0,
        game_state: GameState | None = None,
    ) -> PlanDecision:
        t0 = time.perf_counter()
        stage = game_stage(state)
        legal = generate_fast_moves(state, allow_foundation_rollback=True)
        if not legal:
            return PlanDecision(
                state_id=f"{state.zhash:016x}",
                stage=stage,
                model_version=self.model_version,
                legal_moves=0,
                simulations=0,
                search_depth=0,
                decision_time_ms=(time.perf_counter() - t0) * 1000.0,
                est_win_prob=0.0,
                selected_fast_move=None,
                selected_move=None,
                ranked_reports=[],
                state_features=[],
                candidate_action_features=[],
                selected_action_idx=0,
                visit_stats=[],
                pattern_sig="",
                action_type="",
                tree_reused=self._last_reused,
            )

        # Compute full observable features & priors for experience replay + search guidance
        _, sf, a_feats = compute_move_priors(
            state, legal, self.model_bundle, self.memory_db, avoid_hashes
        )
        rtree, reports, sims = run_uct_search(
            state,
            time_budget_ms=self.time_budget_ms,
            exploration_c=self.exploration_c,
            max_rollout_depth=self.max_rollout_depth,
            seed=seed,
            tree=self.tree,
            model_bundle=self.model_bundle,
            strategic_memory=self.memory_db,
            avoid_hashes=avoid_hashes,
        )
        self.tree = rtree

        if reports:
            chosen_fm = reports[0].move
            est_win = reports[0].est_win_prob
        else:
            chosen_fm = legal[0]
            est_win = 0.0

        # Build aligned visit statistics vector over `legal` for policy training
        visits_by_mv = {mv: ch.visits for mv, ch in rtree.root.children.items()}
        visit_stats = [int(visits_by_mv.get(mv, 0)) for mv in legal]
        try:
            sel_idx = legal.index(chosen_fm)
        except ValueError:
            sel_idx = 0

        # Estimate deepest explored node
        depth = 0
        stack = [rtree.root]
        while stack:
            cur = stack.pop()
            if cur.depth > depth:
                depth = cur.depth
            if len(stack) < 64:
                stack.extend(cur.children.values())

        dt_ms = (time.perf_counter() - t0) * 1000.0
        mv_obj = fast_move_to_move(state, chosen_fm, game_state=game_state)
        psig = pattern_signature(state, chosen_fm)
        atype = ACTION_TYPE_NAMES.get(chosen_fm.kind, "OTHER")
        return PlanDecision(
            state_id=f"{state.zhash:016x}",
            stage=stage,
            model_version=self.model_version,
            legal_moves=len(legal),
            simulations=sims,
            search_depth=depth,
            decision_time_ms=dt_ms,
            est_win_prob=est_win,
            selected_fast_move=chosen_fm,
            selected_move=mv_obj,
            ranked_reports=reports,
            state_features=[float(x) for x in sf.tolist()],
            candidate_action_features=[[float(x) for x in row] for row in a_feats.tolist()],
            selected_action_idx=sel_idx,
            visit_stats=visit_stats,
            pattern_sig=psig,
            action_type=atype,
            tree_reused=self._last_reused,
        )

    def plan_game_state(
        self,
        game_state: GameState,
        avoid_hashes: set[int] | None = None,
        seed: int = 0,
    ) -> PlanDecision:
        return self.plan_fast(from_game_state(game_state), avoid_hashes=avoid_hashes, seed=seed, game_state=game_state)


def compute_shaping_reward(prev_state: FastState, next_state: FastState, move: FastMove) -> float:
    """Small unbiased potential-based shaping reward anchored below true win (+1)."""
    r = 0.0
    if move.reveals_hidden:
        r += 0.015
    if next_state.foundation_count > prev_state.foundation_count:
        r += 0.012
    elif move.kind in (MV_T2F, MV_W2F):
        r += 0.005
    return r
