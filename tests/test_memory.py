"""Unit tests for persistent SessionMemory and draw-loop detection."""

from pathlib import Path

from engine.card import HEARTS, Card
from solver.memory import SessionMemory


def test_memory_detects_draw_loop_and_resets_on_progress(tmp_path: Path):
    mem = SessionMemory(log_path=tmp_path / "mem.jsonl", max_no_progress_draws=6)
    mem.record_state("abc123", Card(HEARTS, 2, True))
    for _ in range(6):
        mem.record_move("abc123", "draw_stock", "Draw 1 card", 42.0, 300, 0.9)
    reason = mem.should_stop_for_loop("abc123")
    assert reason is not None
    assert "no playable progress" in reason
    assert (tmp_path / "mem.jsonl").exists()

    # Non-draw progress clears loop counters
    mem.record_move("def456", "tableau_to_foundation", "Move AH", 38.0, 250, 0.95)
    assert mem.draws_since_progress == 0
    assert mem.should_stop_for_loop("def456") is None


def test_memory_detects_repeated_waste_cycle(tmp_path: Path):
    mem = SessionMemory(log_path=tmp_path / "mem2.jsonl", max_no_progress_draws=40)
    seq = [
        Card(HEARTS, 2, True), Card(HEARTS, 5, True),
        Card(HEARTS, 2, True), Card(HEARTS, 5, True),
        Card(HEARTS, 2, True), Card(HEARTS, 5, True),
    ]
    for i, c in enumerate(seq):
        mem.record_state(f"s{i}", c)
        mem.record_move(f"s{i}", "draw_stock", "Draw", 35.0, 200, 0.85)
        mem.record_move(f"s{i}", "draw_stock", "Draw", 35.0, 200, 0.85)
        mem.record_move(f"s{i}", "draw_stock", "Draw", 35.0, 200, 0.85)
    reason = mem.should_stop_for_loop("s5")
    assert reason is not None
    assert "cycle" in reason.lower()
