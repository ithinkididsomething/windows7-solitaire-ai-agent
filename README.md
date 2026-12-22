# Windows 7 Solitaire AI Agent

An autonomous Python AI agent and `<100ms` anytime decision engine for playing the classic **Microsoft Windows 7 Solitaire (Klondike)** desktop application using computer vision, exact Klondike rules, compact bitmask state representation, Zobrist hashing, strategic lookahead search, and DPI-aware mouse execution with post-move verification.

## Features

- **Autonomous Desktop Perception**:
  - DPI-aware window discovery and capture via `mss` + Win32 `ctypes` (`Per-Monitor V2`).
  - Relative/contour-based board detection (no hardcoded absolute coordinates).
  - Phase-exact Windows 7 Solitaire tableau stack segmentation (separates face-down card backs from face-up cards).
  - Shift-invariant corner rank/suit template recognition — marks low-confidence cards `UNKNOWN` instead of guessing.
  - **Capture Invisibility**: Uses Windows `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` so the agent GUI remains visible to you while staying invisible to its own screen-capture computer vision.
- **High-Performance `<100ms` Anytime Decision Engine**:
  - Compact integer/bitmask state representation (`engine/fast_state.py`) with 52-bit `known_mask` card accounting and deterministic 64-bit canonical Zobrist hashing.
  - Separate legality (`engine/rules.py`, `engine/fast_state.py`) and configurable strategic evaluation (`solver/strategy.py`).
  - Top-5 ranked candidate output with `score`, `immediate_score`, `lookahead_score`, `risk_penalty`, `confidence`, and `reason`.
  - Iterative-deepening beam-pruned lookahead with transposition table (`solver/anytime_engine.py`).
  - Full search suite (`solver/search.py`): **Best-First**, **A\***, **Beam**, and **Iterative Deepening DFS**.
- **Real-Time Data Analysis & Revelation Tracking** (`solver/analytics.py`):
  - Tracks knowledge growth (`seen/52`), newly revealed cards, unseen pool breakdown by suit/colour/Ace/King, next needed foundation targets, position transitions, information gain, and stagnation alerts.
- **DPI-Scaled Interactive GUI** (`interface/gui.py`):
  - Modern dark emerald control dashboard scaled dynamically for HiDPI displays (including `2560x1600` at 200% DPI).
  - Modes: **Inspect**, **Analyse Live**, **Step Move**, **Autoplay**, and **Stop** (plus top-left corner emergency mouse failsafe abort).
- **Safe Autonomous Execution**:
  - Every move is independently validated before dispatch, executed via smooth DPI-aware click/drag, and verified against post-move screen changes and reconstructed state.

## Project Structure

```text
solitaire-agent/
├── main.py                       # CLI entrypoint (inspect, analyse, step, autoplay, simulate, gui)
├── config/
│   └── settings.py               # Perception, solver, and execution configuration
├── engine/
│   ├── card.py                   # Card model (suit 0..3, rank 1..13, cardID 0..51)
│   ├── game_state.py             # Structured GameState & Move models
│   ├── rules.py                  # Independent Klondike rule validator & apply_move
│   ├── move_generator.py         # Complete legal move generator
│   ├── state_hash.py             # Canonical state key & hash
│   └── fast_state.py             # Compact bitmask state, Zobrist hash & fast move engine
├── solver/
│   ├── evaluator.py              # Strategic state evaluator & safe-foundation check
│   ├── heuristics.py             # Move prioritization heuristics
│   ├── search.py                 # Best-First, A*, Beam, and IDDFS search algorithms
│   ├── planner.py                # High-level planner wrapper
│   ├── strategy.py               # Configurable StrategyWeights & top-5 move ranking
│   ├── anytime_engine.py         # <100ms anytime lookahead search & JSON DecisionResult
│   ├── analytics.py              # Longitudinal revelation & card-transition analytics
│   └── benchmark.py              # Headless self-play benchmark suite
├── perception/
│   ├── screen_capture.py         # DPI-aware window discovery, capture & capture exclusion
│   ├── board_detection.py        # Green felt, column & phase-exact tableau detection
│   ├── card_recognition.py       # Corner glyph extraction & template matching
│   └── state_reconstruction.py   # Visual-to-GameState reconstruction & coordinate map
├── execution/
│   ├── mouse_controller.py       # DPI-aware ctypes mouse control & failsafe abort
│   ├── action_executor.py        # Validated logical-to-physical move execution
│   └── move_verifier.py          # Expected vs observed state & image-diff verifier
├── interface/
│   ├── dashboard.py              # Console dashboard formatter
│   └── gui.py                    # HiDPI-scaled Tkinter control GUI
├── templates/                    # Normalized card rank & suit glyph templates
└── tests/                        # Unit tests (23/23 passing)
```

## Measured Benchmarks

**Anytime Engine Stage Breakdown (`seed=42`, `draw=1`):**

| Stage | Target | Measured |
|---|---:|---:|
| State update | `5.0ms` | **`0.172ms`** |
| Legal move generation | `5.0ms` | **`0.086ms`** |
| Strategic evaluation | `10.0ms` | **`0.401ms`** |
| Lookahead search (depth `6`, `1,884` states, `1,054` dups cut) | `60.0ms` | **`69.627ms`** |
| **Total decision time** | **`100.0ms`** | **`70.48ms`** |

**10-Deal Headless Self-Play Benchmark (`25ms` search budget):**
- **Win Rate**: `3 / 10` (`30.0%`)
- **Avg Moves**: `84.8`
- **Avg Latency**: `30.59ms` | **P95 Latency**: `32.05ms`
- **Peak Memory**: `80.7 KB`

## Quick Start

### 1. Install Dependencies

```powershell
uv venv .venv
uv pip install -r requirements.txt
```

### 2. Run the Agent

```powershell
# Launch the HiDPI desktop GUI (invisible to its own computer vision)
.venv\Scripts\python main.py gui

# Read-only desktop & Solitaire window inspection
.venv\Scripts\python main.py inspect

# Read-only live board analysis (default mode, never clicks)
.venv\Scripts\python main.py analyse

# Step-by-step interactive play
.venv\Scripts\python main.py step

# Autonomous live gameplay (move mouse to top-left corner to abort)
.venv\Scripts\python main.py autoplay

# Headless solver benchmark
.venv\Scripts\python -c "from solver.benchmark import run_benchmark; print(run_benchmark(num_deals=20).summary())"
```

### 3. Run Unit Tests

```powershell
.venv\Scripts\pytest -v
```

## Safety Constraints
- Never restarts, shuffles, or alters your running Solitaire game settings.
- Never modifies Windows Solitaire memory or game files.
- Never guesses hidden or low-confidence cards (explicitly marks them `UNKNOWN`).
- Refuses to execute any move that fails independent Klondike rule validation.
- Move the cursor to `(0, 0)` (top-left corner) at any time during `autoplay` to trigger the immediate failsafe abort.
