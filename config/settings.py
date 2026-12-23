"""Configuration settings for the Windows 7 Solitaire AI Agent."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = BASE_DIR / "templates"
CAPTURES_DIR = BASE_DIR / "captures"

ExecutionMode = Literal["analyse", "step", "autoplay"]
DrawMode = int  # 1 or 3
ScoringMode = Literal["standard", "vegas", "none", "unknown"]


@dataclass
class PerceptionConfig:
    window_title_keywords: tuple[str, ...] = ("solitaire",)
    window_class_names: tuple[str, ...] = ("Solitaire",)
    min_board_width: int = 300
    min_board_height: int = 200
    card_match_threshold: float = 0.72
    face_down_sat_threshold: float = 40.0
    green_felt_hue_range: tuple[int, int] = (35, 95)
    green_felt_sat_min: int = 35
    green_felt_val_min: int = 30
    save_debug_captures: bool = False


@dataclass
class SolverConfig:
    default_algorithm: Literal["astar", "best_first", "beam", "iddfs"] = "best_first"
    max_states: int = 25000
    max_time_seconds: float = 5.0
    beam_width: int = 200
    iddfs_max_depth: int = 40
    allow_foundation_rollback: bool = True
    safe_auto_foundation: bool = False  # Evaluated strategically by default
    max_stock_recycles: int = 20


@dataclass
class ExecutionConfig:
    default_mode: ExecutionMode = "analyse"
    animation_wait_seconds: float = 0.16
    stock_click_wait_seconds: float = 0.48
    wait_for_settle: bool = True
    stock_settle_max_seconds: float = 0.95
    drag_settle_max_seconds: float = 0.55
    settle_poll_interval_seconds: float = 0.045
    settle_diff_threshold: float = 0.0008
    drag_duration_seconds: float = 0.07
    drag_steps: int = 6
    click_hold_seconds: float = 0.02
    max_retries_per_move: int = 2
    max_consecutive_replans: int = 8
    max_total_moves: int = 400
    failsafe_corner_px: int = 5
    verify_after_each_move: bool = True


@dataclass
class AgentConfig:
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
