"""Lightweight console dashboard for the Windows 7 Solitaire AI Agent."""

from __future__ import annotations

from dataclasses import dataclass

from engine.game_state import GameState, Move
from solver.search import SearchResult


@dataclass
class DashboardSnapshot:
    status: str
    mode: str
    state: GameState | None = None
    legal_move_count: int = 0
    search_result: SearchResult | None = None
    planned_moves: list[Move] | None = None
    warnings: list[str] | None = None


def render_dashboard(snapshot: DashboardSnapshot) -> str:
    """Formats board info, solver metrics, planned moves, and status for terminal display."""
    lines: list[str] = []
    bar = "=" * 68
    lines.append(bar)
    lines.append(f" WINDOWS 7 SOLITAIRE AI AGENT | Mode: {snapshot.mode.upper()} | Status: {snapshot.status}")
    lines.append(bar)

    if snapshot.state is not None:
        s = snapshot.state
        lines.append("[Board Information]")
        lines.append(
            f"  Draw Mode: Draw-{s.draw_mode} | Scoring: {s.scoring_mode} | "
            f"Foundations: {s.foundation_count}/52"
        )
        lines.append(
            f"  Hidden Cards: {s.hidden_tableau_count} | Visible Known: {s.visible_card_count} | "
            f"Unknown: {s.unknown_card_count}"
        )
        lines.append(f"  Stock: {len(s.stock)} | Waste: {len(s.waste)} | Pass: {s.stock_passes}")
        lines.append("")
        lines.append(s.summary())
        lines.append("")

    lines.append("[Solver Information]")
    lines.append(f"  Legal Moves: {snapshot.legal_move_count}")
    if snapshot.search_result is not None:
        r = snapshot.search_result
        lines.append(
            f"  Algorithm: {r.algorithm} | Explored: {r.states_explored} | "
            f"Duplicates: {r.duplicates_discarded}"
        )
        lines.append(
            f"  Max Depth: {r.max_depth_reached} | Time: {r.search_time_seconds:.3f}s | "
            f"Path Length: {len(r.moves)} | Guaranteed: {r.guaranteed}"
        )
        lines.append(f"  Outcome: {r.stopped_reason}")

    moves = snapshot.planned_moves if snapshot.planned_moves is not None else (
        snapshot.search_result.moves if snapshot.search_result else []
    )
    lines.append("")
    lines.append("[Planned Moves]")
    if not moves:
        lines.append("  (none)")
    else:
        for i, m in enumerate(moves[:15], start=1):
            lines.append(f"  {i}. {m.describe()}")
        if len(moves) > 15:
            lines.append(f"  ... ({len(moves) - 15} more move(s))")

    if snapshot.warnings:
        lines.append("")
        lines.append("[Warnings]")
        for w in snapshot.warnings:
            lines.append(f"  ! {w}")

    lines.append(bar)
    return "\n".join(lines)
