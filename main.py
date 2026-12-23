"""CLI entrypoint for the Windows 7 Solitaire AI Agent.

Modes:
  analyse    (default) Observe board, reconstruct state, search, print plan. Never clicks.
  step       Execute one verified move per confirmation prompt.
  autoplay   Autonomous loop: observe -> plan -> execute -> verify -> replan until done.
  inspect    Perform read-only desktop & Solitaire window inspection.
  simulate   Run a simulated game and benchmark all 4 search algorithms.
"""

from __future__ import annotations

import argparse
import sys

from config.settings import AgentConfig, CAPTURES_DIR
from engine.game_state import GameState
from engine.move_generator import generate_legal_moves
from engine.rules import apply_move
from execution.action_executor import ActionExecutor
from execution.mouse_controller import FailsafeTriggered
from execution.move_verifier import verify_move
from interface.dashboard import DashboardSnapshot, render_dashboard
from perception.screen_capture import capture_window, find_solitaire_window, inspect_desktop
from perception.state_reconstruction import StateReconstructor
from memory.database import MemoryDB
from solver.analytics import GameAnalytics
from solver.planner import Planner
from solver.search import benchmark_algorithms


def run_inspect(config: AgentConfig) -> int:
    report = inspect_desktop(config.perception)
    print(report.summary())
    return 0 if report.solitaire_open else 1


def run_simulate(config: AgentConfig, seed: int, draw_mode: int) -> int:
    state = GameState.deal_random(seed=seed, draw_mode=draw_mode, hide_unseen=False)
    print(f"Simulating random Klondike game (seed={seed}, draw={draw_mode})...")
    print(state.summary())
    print("\nBenchmarking search algorithms:")
    results = benchmark_algorithms(state, config.solver)
    for res in results:
        print("  " + res.summary())
    best = max(results, key=lambda r: (r.solved, r.best_score))
    print("\n" + render_dashboard(
        DashboardSnapshot(
            status="Game won" if best.solved else "No verified winning path found",
            mode="simulate",
            state=state,
            legal_move_count=len(generate_legal_moves(state)),
            search_result=best,
        )
    ))
    return 0


def run_agent(config: AgentConfig, mode: str, algorithm: str, draw_mode: int) -> int:
    report = inspect_desktop(config.perception)
    print(report.summary())
    if not report.solitaire_open:
        print("\nSolitaire is not open. Refusing to launch another application.")
        return 1
    if report.is_minimized or not report.is_board_visible or report.window is None:
        print("\nSolitaire board is not currently visible on screen. Restore/uncover the window first.")
        return 2

    reconstructor = StateReconstructor(config=config.perception)
    planner = Planner(config=config.solver)
    executor = ActionExecutor(config=config.execution)
    analytics = GameAnalytics()

    win = report.window
    prev_state: GameState | None = None
    consecutive_replans = 0
    total_moves = 0

    try:
        while total_moves < config.execution.max_total_moves:
            print("\nStatus: Observing board")
            win = find_solitaire_window(config.perception)
            if win is None or win.is_minimized:
                print("Solitaire window disappeared or was minimized. Stopping.")
                return 2

            before_img = capture_window(win)
            if config.perception.save_debug_captures:
                import cv2
                CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(CAPTURES_DIR / "latest.png"), before_img)

            print("Status: Reconstructing state")
            recon = reconstructor.reconstruct(
                before_img,
                origin_x=win.client_rect.left,
                origin_y=win.client_rect.top,
                draw_mode=draw_mode,
                previous_state=prev_state,
            )
            state = recon.state

            if state.is_won:
                print(render_dashboard(DashboardSnapshot(status="Game won", mode=mode, state=state)))
                return 0

            legal = generate_legal_moves(state, allow_foundation_rollback=config.solver.allow_foundation_rollback)
            insight = analytics.record(state)
            print("\n[Data Analysis]")
            print(insight.summary())
            print("Status: Searching")
            result = planner.plan(state, algorithm=algorithm)

            status = "Path found" if result.moves else "No verified winning path found"
            print(render_dashboard(
                DashboardSnapshot(
                    status=status,
                    mode=mode,
                    state=state,
                    legal_move_count=len(legal),
                    search_result=result,
                    warnings=recon.warnings,
                )
            ))

            if mode == "analyse":
                return 0

            if not result.moves:
                return 0

            move = result.moves[0]
            if mode == "step":
                ans = input(f"\nExecute move: {move.describe()} [y/N]: ").strip().lower()
                if ans != "y":
                    print("Stopped by user.")
                    return 0

            print(f"Status: Executing move -> {move.describe()}")
            expected = apply_move(state, move)
            outcome = executor.execute(state, move, recon)
            if not outcome.issued:
                print(f"Move not executed: {outcome.reason}")
                return 3

            total_moves += 1
            if config.execution.verify_after_each_move:
                print("Status: Verifying move")
                after_img = capture_window(win)
                after_recon = reconstructor.reconstruct(
                    after_img,
                    origin_x=win.client_rect.left,
                    origin_y=win.client_rect.top,
                    draw_mode=state.draw_mode,
                    previous_state=expected,
                )
                ver = verify_move(expected, after_recon.state, before_img, after_img)
                print(f"Verification: {ver.summary()}")
                if ver.verified:
                    consecutive_replans = 0
                    prev_state = after_recon.state
                else:
                    consecutive_replans += 1
                    prev_state = None
                    print("Status: Replanning")
                    if consecutive_replans >= config.execution.max_consecutive_replans:
                        print("Too many consecutive mismatches/replans. Stopping safely.")
                        return 4
            else:
                prev_state = expected

    except FailsafeTriggered as exc:
        print(f"\nABORTED: {exc}")
        return 5

    print("Reached max_total_moves limit.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autonomous Windows 7 Solitaire (Klondike) AI Agent")
    parser.add_argument(
        "mode",
        nargs="?",
        default="analyse",
        choices=["inspect", "analyse", "step", "autoplay", "simulate", "gui", "train-sim", "train-gui", "evaluate", "memory-stats"],
        help="Operating mode (default: analyse)",
    )
    parser.add_argument(
        "--algorithm",
        default="astar",
        choices=["astar", "best_first", "beam", "iddfs"],
        help="Search algorithm (default: astar)",
    )
    parser.add_argument("--draw", type=int, default=1, choices=[1, 3], help="Draw mode (1 or 3)")
    parser.add_argument("--seed", type=int, default=42, help="Seed for simulate mode")
    parser.add_argument("--games", type=int, default=100, help="Number of games for train-sim/train-gui")
    parser.add_argument("--batch-size", type=int, default=20, help="Incremental training batch size")
    parser.add_argument("--eval-deals", type=int, default=40, help="Held-out deals for evaluation")
    parser.add_argument("--confirm-active-desktop", action="store_true", help="Required safety flag for train-gui")
    parser.add_argument("--max-states", type=int, default=15000, help="Max explored states per search")
    parser.add_argument("--max-time", type=float, default=5.0, help="Max search time in seconds")
    parser.add_argument("--save-debug", action="store_true", help="Save debug capture images")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = AgentConfig()
    config.solver.default_algorithm = args.algorithm
    config.solver.max_states = args.max_states
    config.solver.max_time_seconds = args.max_time
    config.perception.save_debug_captures = args.save_debug

    if args.mode == "gui":
        from interface.gui import launch_gui
        return launch_gui(config)
    if args.mode == "inspect":
        return run_inspect(config)
    if args.mode == "simulate":
        return run_simulate(config, seed=args.seed, draw_mode=args.draw)
    if args.mode == "memory-stats":
        import json
        db = MemoryDB()
        print(json.dumps(db.stats_summary(), indent=2))
        db.close()
        return 0
    if args.mode == "train-sim":
        import json
        from training.simulator import run_incremental_training
        db = MemoryDB()
        rep = run_incremental_training(
            db, total_games=args.games, batch_size=args.batch_size, draw_mode=args.draw, eval_deals=args.eval_deals
        )
        print(json.dumps(rep, indent=2))
        db.close()
        return 0
    if args.mode == "train-gui":
        import json
        from training.gui_trainer import run_real_gui_training
        db = MemoryDB()
        rep = run_real_gui_training(
            db, num_games=args.games, draw_mode=args.draw, confirm_active_desktop=args.confirm_active_desktop, config=config
        )
        print(json.dumps(rep, indent=2))
        db.close()
        return 0
    if args.mode == "evaluate":
        from decision_engine.strategic_planner import StrategicPlanner
        from training.evaluator import evaluate_baseline_algo, evaluate_policy_on_deals
        db = MemoryDB()
        seeds = list(range(90000, 90000 + args.eval_deals))
        for algo in ("greedy", "beam", "nested_rollout"):
            print(evaluate_baseline_algo(algo, seeds, draw_mode=args.draw).summary())
        print(evaluate_policy_on_deals("uct_v0_heuristic", seeds, draw_mode=args.draw, model_bundle=None).summary())
        planner = StrategicPlanner(memory_db=db)
        if planner.model_bundle is not None:
            print(evaluate_policy_on_deals(planner.model_version, seeds, draw_mode=args.draw, model_bundle=planner.model_bundle, memory_db=db).summary())
        db.close()
        return 0
    return run_agent(config, mode=args.mode, algorithm=args.algorithm, draw_mode=args.draw)


if __name__ == "__main__":
    raise SystemExit(main())
