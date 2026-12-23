# Windows 7 Solitaire AI Agent

An autonomous Python AI agent and `<100 ms` anytime decision engine that plays the classic **Microsoft Windows 7 Solitaire (Klondike)** desktop application using computer vision, exact Klondike rules, compact bitmask state representation, Zobrist hashing, strategic lookahead search, SQLite 4-layer memory, and DPI-aware mouse execution with post-move verification.

> **Pure screen-based autonomy:** No memory reading, no game-file tampering, no DLL injection, and no cloned Solitaire UI. The agent only sees live pixels and dispatches standard mouse actions.

---

## Highlights

- **50.0% Draw-1 Win Rate (`15 / 30` deals)** with `beam` (`AnytimeEngine`, strictly non-clairvoyant `hide_unseen=True`, 95% Wilson CI: `[33.2%, 66.8%]`) — **+23.3 pp** after eliminating pointless sideways tableau shuffles.
- **Verified Live Windows 7 Solitaire Win:** `52 / 52` foundation cards completed in **62 moves (`51.0 s` wall-clock)**.
- **Fast Anytime Search:** `P50 = 20.1 ms` / `P95 = 20.3 ms` in simulation (`22,383 states/sec`), `P50 = 65.2 ms` / `P95 = 65.5 ms` live on desktop (`n = 1,663` verified GUI decisions).
- **Zero-Warning Tall-Stack Vision:** Dynamically detects compressed horizontal card-top borders (`~68px → ~65px` on 11-card runs), backed by 52/52 local CC0 playing-card reference assets and shift-invariant rank/suit templates.
- **Strict Loop & Cycle Prevention:** Canonical Zobrist transposition tables, 12-move card-bounce and 10-move pile-pair detectors, anti-sideways-shuffle scoring, and a bounded no-progress draw guard.
- **Capture-Invisible GUI:** Uses Win32 `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` so the control dashboard stays visible to you while remaining invisible to its own screen capture.

---

## Benchmarks

### Solver Comparison — Same 30 Draw-1 Deals (`seeds 96000..96029`, `hide_unseen=True`)

| Engine | Wins | Win Rate | 95% Wilson CI | Avg Found. | Avg Revealed | Avg Moves / Win | P50 (ms) | P95 (ms) | Max (ms) | States / sec |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` | 0 / 30 | 0.0% | `[0.0%, 11.4%]` | 3.47 | 6.03 | — | 0.15 | 0.39 | 0.77 | 11,397 |
| `nested_rollout` | 0 / 30 | 0.0% | `[0.0%, 11.4%]` | 2.90 | 4.90 | — | 3.11 | 7.51 | 14.75 | 5,777 |
| `beam` *(pre-shuffle-fix)* | 8 / 30 | 26.7% | `[14.2%, 44.4%]` | 23.63 | 15.23 | 186.3 | 20.18 | 20.44 | 32.91 | 18,064 |
| `uct_v0_18ms` | 9 / 30 | 30.0% | `[16.7%, 47.9%]` | 25.33 | 14.70 | 183.8 | 19.09 | 20.14 | 253.19 | 1,377 |
| **`beam` *(current)*** | **15 / 30** | **50.0%** | **`[33.2%, 66.8%]`** | **30.87** | **15.90** | **137.2** | **20.14** | **20.31** | **24.90** | **22,383** |

Full details and raw metrics are documented in [BENCHMARKS.md](BENCHMARKS.md).

### Live Desktop Telemetry (SQLite `source='real_gui'`)

Simulated games (`source='simulation'`) and real Windows 7 Solitaire games (`source='real_gui'`) are strictly separated in the database.

| Metric | Measured Value |
| --- | ---: |
| Live GUI games recorded | `26` (`11` Draw-1 with **1 win**, `15` Draw-3) |
| Simulated Draw-1 training games | `100` (`12` wins, replay buffer: `16,479` rows) |
| Verified live decisions logged | `1,663` (avg depth `7.75` plies, avg `909.6` nodes) |
| Live decision latency | Min `0.4 ms` · Avg `47.2 ms` · **P50 `65.2 ms`** · **P95 `65.5 ms`** · P99 `65.9 ms` |
| Strategic patterns tracked | `85` (Bayesian-smoothed priors) |
| Model promotion gate | `4` candidate checkpoints evaluated (`v0_heuristic` active; regressing checkpoints auto-rejected) |

### Computer Vision Verification

- **Reference database:** All 52 CC0 playing-card assets stored locally in `assets/card_references/`.
- **Clean board captures:** `0` warnings across standard Draw-1, Draw-3, non-maximized `1600px`, partial black-suit (`Q♣`/`Q♠`, `K♣`/`K♠`), and compressed 11-card tall-stack boards (`33/33` face-up tableau cards recognized with `0` warnings).
- **Unknown-card honesty:** Ambiguous or low-confidence cards are explicitly marked `UNKNOWN` rather than guessed.
- **Animation settle:** ROI-based `wait_until_rect_settled()` waits for Win7's 3D card flip to finish (~`445 ms`) before verifying the board.

---

## Architecture

```mermaid
flowchart LR
    A["Screen Capture<br/>(mss, WDA_EXCLUDEFROMCAPTURE)"] --> B["Board Detection<br/>(HSV felt + flat top-border scan)"]
    B --> C["Hybrid Card Recognizer<br/>(Templates + 52 CC0 refs)"]
    C --> D["Zobrist FastState<br/>(compact int codes + bitmasks)"]
    D --> E["Anytime Engine<br/>(P50 20ms sim / 65ms live)"]
    E --> F["LoopController<br/>(12-move window + shuffle guard)"]
    F --> G["Action Executor<br/>(DPI-aware mouse + ROI verify)"]
    G --> H["SQLite 4-Layer Memory<br/>(real_gui vs simulation)"]
```

```text
windows7-solitaire-ai-agent/
├── main.py                  # CLI entrypoint (gui, inspect, analyse, step, autoplay, simulate, train-sim, evaluate, memory-stats)
├── BENCHMARKS.md            # Detailed benchmark tables & SQLite telemetry
├── config/settings.py       # Perception, solver, and execution configuration
├── engine/                  # Card model, GameState, exact Klondike rules, move generator, Zobrist FastState
├── perception/              # DPI-aware capture, board/tall-stack detection, hybrid card recognition, state reconstruction
├── solver/                  # Strategy weights, <100ms anytime engine, loop controller, analytics, search algorithms
├── decision_engine/         # Belief state, stock compression, PUCT/MCTS tree, multistage evaluator, planner
├── learning/                # Observable-only features & pure-NumPy Value/Policy models + replay buffer
├── memory/                  # SQLite WAL 4-layer persistent memory (games, decisions, experience, patterns, models)
├── training/                # Non-clairvoyant simulator, paired CI evaluator, safety-locked real-GUI trainer
├── execution/               # DPI-aware mouse controller, validated action executor, post-move verifier
├── interface/               # HiDPI-scaled dark emerald Tkinter GUI & console dashboard
├── assets/                  # 52 CC0 card references, rank/suit templates, source manifest
├── templates/               # Normalized corner glyph templates
└── tests/                   # 67 automated unit & regression tests
```

---

## Quick Start

### 1. Install

```powershell
uv venv .venv
uv pip install -r requirements.txt
```

### 2. Run

```powershell
# Launch the HiDPI desktop GUI (invisible to its own computer vision)
.venv\Scripts\python main.py gui

# Read-only desktop & Solitaire window inspection
.venv\Scripts\python main.py inspect

# Read-only live board analysis (never clicks)
.venv\Scripts\python main.py analyse

# Execute one verified move per step
.venv\Scripts\python main.py step

# Autonomous live play (move cursor to top-left corner to abort immediately)
.venv\Scripts\python main.py autoplay

# Query persistent SQLite memory stats
.venv\Scripts\python main.py memory-stats
```

### 3. Test

```powershell
.venv\Scripts\pytest -q
```

---

## Safety & Integrity

- Never restarts, shuffles, or changes settings in your running Solitaire game.
- Never inspects Solitaire process memory or game files.
- Never guesses hidden or low-confidence cards (`UNKNOWN` is explicit).
- Validates every move against independent Klondike rules before dispatching mouse input.
- Stops cleanly on window occlusion, focus change, no-progress draw limits, or cursor failsafe at `(0, 0)`.

## License

Reference playing-card assets in `assets/` are CC0 / public domain (recorded in `assets/source_manifest.json`).
