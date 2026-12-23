"""Belief-aware DecisionNode / ChanceNode search tree with UCT and tree reuse."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from engine.fast_state import FastMove, FastState, fast_move_to_move


@dataclass
class ChanceNode:
    """Represents a hidden-card reveal outcome branch under a decision edge."""

    card_id: int  # -1 represents an unobserved generic reveal
    visits: int = 0
    total_value: float = 0.0

    @property
    def mean_value(self) -> float:
        return self.total_value / self.visits if self.visits > 0 else 0.0


@dataclass
class DecisionNode:
    """Represents an observable Klondike game state inside the decision tree."""

    state: FastState
    parent: "DecisionNode | None" = None
    action_from_parent: FastMove | None = None
    depth: int = 0
    visits: int = 0
    total_value: float = 0.0
    prior: float = 0.5
    children: dict[FastMove, "DecisionNode"] = field(default_factory=dict)
    chance_outcomes: dict[FastMove, dict[int, ChanceNode]] = field(default_factory=dict)
    untried_moves: list[FastMove] = field(default_factory=list)
    untried_priors: dict[FastMove, float] = field(default_factory=dict)

    @property
    def mean_value(self) -> float:
        return self.total_value / self.visits if self.visits > 0 else 0.0

    def win_probability_estimate(self) -> float:
        """Estimated normalized win probability in [0, 1]."""
        if self.state.is_won:
            return 1.0
        return max(0.0, min(1.0, self.mean_value))

    def wilson_ci_95(self) -> tuple[float, float]:
        """95% Wilson score confidence interval for estimated win probability."""
        n = self.visits
        if n == 0:
            return 0.0, 1.0
        p = self.win_probability_estimate()
        z = 1.96
        denom = 1.0 + (z * z) / n
        center = (p + (z * z) / (2 * n)) / denom
        half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4 * n)) / n)) / denom
        return max(0.0, center - half), min(1.0, center + half)

    def uct_score(self, exploration_c: float = 1.15) -> float:
        if self.visits == 0:
            return float("inf")
        parent_n = self.parent.visits if self.parent and self.parent.visits > 0 else 1
        return self.mean_value + exploration_c * math.sqrt(math.log(max(1, parent_n)) / self.visits)

    def puct_score(self, c_puct: float = 1.35) -> float:
        """PUCT selection combining empirical Q(s,a) with learned policy prior P(s,a)."""
        parent_n = self.parent.visits if self.parent and self.parent.visits > 0 else 1
        u = c_puct * max(0.02, self.prior) * math.sqrt(float(parent_n)) / (1.0 + self.visits)
        q = self.mean_value if self.visits > 0 else 0.5
        return q + u

    def record_chance(self, move: FastMove, card_id: int, value: float) -> None:
        cmap = self.chance_outcomes.setdefault(move, {})
        cnode = cmap.get(card_id)
        if cnode is None:
            cnode = ChanceNode(card_id=card_id)
            cmap[card_id] = cnode
        cnode.visits += 1
        cnode.total_value += value

    def render(self, max_depth: int = 2, indent: int = 0) -> str:
        """Returns a readable textual representation of the decision tree."""
        pad = "  " * indent
        if self.action_from_parent is None:
            header = f"{pad}ROOT (visits={self.visits}, est_win={self.win_probability_estimate():.1%})"
        else:
            mv = fast_move_to_move(self.parent.state, self.action_from_parent) if self.parent else None
            label = mv.describe() if mv else str(self.action_from_parent)
            header = f"{pad}|-- {label} (n={self.visits}, est_win={self.win_probability_estimate():.1%})"
        lines = [header]
        if indent >= max_depth:
            return "\n".join(lines)
        ordered = sorted(self.children.values(), key=lambda ch: ch.visits, reverse=True)
        for child in ordered[:5]:
            lines.append(child.render(max_depth=max_depth, indent=indent + 1))
        return "\n".join(lines)


class ReusableDecisionTree:
    """Manages tree persistence and root advancement across verified live moves."""

    def __init__(self, root_state: FastState) -> None:
        self.root = DecisionNode(state=root_state, depth=0)
        self.reused_count: int = 0
        self.reset_count: int = 0

    def advance_root(self, move: FastMove, observed_state: FastState) -> bool:
        """Attempts to reuse the explored subtree matching `move` and `observed_state`.

        Returns True when the subtree was reused, False when discarded & rebuilt.
        """
        child = self.root.children.get(move)
        if child is not None and child.state.zhash == observed_state.zhash:
            child.parent = None
            child.action_from_parent = None
            child.depth = 0
            self.root = child
            self.reused_count += 1
            return True
        self.root = DecisionNode(state=observed_state, depth=0)
        self.reset_count += 1
        return False
