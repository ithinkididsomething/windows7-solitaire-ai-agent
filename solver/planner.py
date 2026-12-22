"""High-level strategic planner for Klondike Solitaire.

Bridges legal move generation, unknown-card awareness, and search algorithms.
"""

from __future__ import annotations

from config.settings import SolverConfig
from engine.game_state import GameState, Move
from engine.move_generator import generate_legal_moves
from solver.evaluator import evaluate_state, possible_hidden_identities
from solver.heuristics import prioritize_moves
from solver.search import SearchResult, run_search


class Planner:
    """Computes the best sequence of legal moves from the current GameState."""

    def __init__(self, config: SolverConfig | None = None) -> None:
        self.config = config or SolverConfig()

    def plan(self, state: GameState, algorithm: str | None = None) -> SearchResult:
        """Calculates the most promising move sequence for `state`."""
        result = run_search(state, algorithm=algorithm, config=self.config)
        # If search produced no moves but legal moves exist, fall back to top prioritized move.
        if not result.moves and not state.is_won:
            legal = prioritize_moves(
                state,
                generate_legal_moves(
                    state,
                    allow_foundation_rollback=self.config.allow_foundation_rollback,
                ),
            )
            if legal:
                result.moves = [legal[0]]
                result.stopped_reason = f"{result.stopped_reason}+heuristic_fallback"
        return result

    def unknown_pool_size(self, state: GameState) -> int:
        return len(possible_hidden_identities(state))

    def score_state(self, state: GameState) -> float:
        return evaluate_state(state)
