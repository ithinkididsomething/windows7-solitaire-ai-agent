"""Automated 100-game real Windows 7 Solitaire GUI trainer (`source='real_gui'`).

SAFETY GATE:
Requires explicit `confirm_active_desktop=True` (CLI `--confirm-active-desktop`) so it
never hijacks the user's open Solitaire game or desktop unless run inside an isolated
Windows VM / dedicated desktop session or explicitly authorized by the user.

Tags every recorded game strictly as `source='real_gui'` in SQLite and uses all 6
termination categories: WON, NATURAL_LOSS, STALLED, ACTION_LIMIT, AUTOMATION_ERROR, INCOMPLETE.
"""

from __future__ import annotations

import ctypes
import time
from typing import Any

from config.settings import AgentConfig
from decision_engine.strategic_planner import StrategicPlanner, compute_shaping_reward
from engine.fast_state import MV_DRAW, MV_RECYCLE, from_game_state
from engine.rules import apply_move
from execution.action_executor import ActionExecutor
from execution.mouse_controller import FailsafeTriggered
from execution.move_verifier import verify_move
from learning.models import DEFAULT_MODELS_DIR, ModelTrainer
from memory.database import MemoryDB
from perception.screen_capture import (
    bring_window_to_front,
    capture_window,
    find_solitaire_window,
    has_child_dialog,
    is_green_felt_board,
    is_win_key_pressed,
)
from perception.state_reconstruction import StateReconstructor


def _send_f2_new_deal() -> None:
    """Sends F2 to classic Windows 7 Solitaire to deal a fresh game."""
    VK_F2 = 0x71
    KEYEVENTF_KEYUP = 0x0002
    user32 = ctypes.windll.user32
    user32.keybd_event(VK_F2, 0, 0, 0)
    time.sleep(0.05)
    user32.keybd_event(VK_F2, 0, KEYEVENTF_KEYUP, 0)


def _dismiss_dialog_enter() -> None:
    VK_RETURN = 0x0D
    KEYEVENTF_KEYUP = 0x0002
    user32 = ctypes.windll.user32
    user32.keybd_event(VK_RETURN, 0, 0, 0)
    time.sleep(0.05)
    user32.keybd_event(VK_RETURN, 0, KEYEVENTF_KEYUP, 0)


def run_real_gui_training(
    db: MemoryDB,
    num_games: int = 100,
    draw_mode: int = 1,
    confirm_active_desktop: bool = False,
    config: AgentConfig | None = None,
    train_every: int = 10,
) -> dict[str, Any]:
    """Plays up to `num_games` actual Windows 7 Solitaire games and stores episodes in SQLite."""
    if not confirm_active_desktop:
        raise RuntimeError(
            "Refusing to run automated real-GUI 100-game training on the active user desktop. "
            "Run inside an isolated Windows VM / separate desktop session, or pass "
            "--confirm-active-desktop explicitly."
        )

    cfg = config or AgentConfig()
    reconstructor = StateReconstructor(config=cfg.perception)
    executor = ActionExecutor(config=cfg.execution)
    planner = StrategicPlanner(memory_db=db, time_budget_ms=55.0)
    trainer = ModelTrainer(models_dir=DEFAULT_MODELS_DIR)
    results: list[dict[str, Any]] = []

    for g in range(1, num_games + 1):
        win = find_solitaire_window(cfg.perception)
        if win is None:
            return {"error": "Windows 7 Solitaire window not found.", "completed_games": len(results), "results": results}

        bring_window_to_front(win, maximize=True)
        time.sleep(0.35)
        if has_child_dialog(win.pid):
            _dismiss_dialog_enter()
            time.sleep(0.30)
        _send_f2_new_deal()
        time.sleep(0.90)

        win = find_solitaire_window(cfg.perception)
        if win is None or win.is_minimized:
            results.append({"game": g, "status": "AUTOMATION_ERROR", "reason": "Solitaire lost/minimized."})
            continue

        img0 = capture_window(win, allow_printwindow_fallback=False)
        if not is_green_felt_board(img0):
            results.append({"game": g, "status": "AUTOMATION_ERROR", "reason": "Board occluded."})
            continue

        recon = reconstructor.reconstruct(img0, win.client_rect.left, win.client_rect.top, draw_mode=draw_mode)
        fstate = from_game_state(recon.state)
        init_hidden = fstate.hidden_tableau_count
        gid = db.start_game(
            source="real_gui",
            draw_mode=recon.state.draw_mode,
            model_version=planner.model_version,
            initial_state_hash=f"{fstate.zhash:016x}",
        )
        planner.reset_game()

        visited: set[int] = {fstate.zhash}
        visited_cnt: dict[int, int] = {fstate.zhash: 1}
        experiences: list[dict[str, Any]] = []
        patterns: list[tuple[str, str]] = []
        draws_np = 0
        moves_done = 0
        errors = 0
        status = "INCOMPLETE"
        reason = "Stopped early"
        won = False

        try:
            for step_i in range(cfg.execution.max_total_moves):
                if is_win_key_pressed():
                    status, reason = "INCOMPLETE", "Aborted by Windows key."
                    break
                win = find_solitaire_window(cfg.perception)
                if win is None or win.is_minimized:
                    status, reason = "AUTOMATION_ERROR", "Solitaire window disappeared."
                    break
                if has_child_dialog(win.pid):
                    status, reason = "NATURAL_LOSS", "Win7 Solitaire modal dialog detected."
                    _dismiss_dialog_enter()
                    break

                if recon.state.is_won:
                    won, status, reason = True, "WON", "All 4 foundations complete."
                    break

                dec = planner.plan_game_state(recon.state, avoid_hashes=visited, seed=g * 1000 + step_i)
                mv = dec.selected_move
                fm = dec.selected_fast_move
                if mv is None or fm is None:
                    status, reason = "NATURAL_LOSS", "No legal moves found."
                    break

                prev_fs = from_game_state(recon.state)
                expected = apply_move(recon.state, mv)
                out = executor.execute(recon.state, mv, recon)
                if not out.issued:
                    errors += 1
                    status, reason = "AUTOMATION_ERROR", out.reason
                    break

                after_img = capture_window(win, allow_printwindow_fallback=False)
                after_recon = reconstructor.reconstruct(
                    after_img,
                    win.client_rect.left,
                    win.client_rect.top,
                    draw_mode=recon.state.draw_mode,
                    previous_state=expected,
                    fast_mode=True,
                )
                ver = verify_move(expected, after_recon.state, img0, after_img)
                moves_done += 1
                if not ver.verified:
                    errors += 1
                    if errors >= 6:
                        status, reason = "AUTOMATION_ERROR", "Exceeded verification mismatch limit."
                        break

                next_fs = from_game_state(after_recon.state)
                shaping = compute_shaping_reward(prev_fs, next_fs, fm)
                if dec.state_features and dec.candidate_action_features:
                    experiences.append(dec.to_experience_dict(shaping_reward=shaping))
                if dec.pattern_sig:
                    patterns.append((dec.pattern_sig, dec.action_type))

                db.record_decision(
                    game_id=gid,
                    decision_number=moves_done,
                    state_hash=dec.state_id,
                    state_features=dec.state_features,
                    legal_moves=dec.legal_moves,
                    ranked_candidates=[r.to_dict() for r in dec.ranked_reports],
                    selected_action=mv.describe(),
                    action_value=dec.est_win_prob,
                    estimated_win_probability=dec.est_win_prob,
                    search_depth=dec.search_depth,
                    nodes_explored=dec.simulations,
                    decision_latency_ms=dec.decision_time_ms,
                    actual_result="VERIFIED" if ver.verified else "MISMATCH",
                )

                planner.advance_after_verified_move(fm, next_fs)
                visited.add(next_fs.zhash)
                visited_cnt[next_fs.zhash] = visited_cnt.get(next_fs.zhash, 0) + 1
                if fm.kind in (MV_DRAW, MV_RECYCLE):
                    draws_np += 1
                elif next_fs.foundation_count > prev_fs.foundation_count or next_fs.hidden_tableau_count < prev_fs.hidden_tableau_count:
                    draws_np = 0
                recon = after_recon
                img0 = after_img
                fstate = next_fs

                if draws_np >= 36 or visited_cnt[next_fs.zhash] >= 5:
                    status, reason = "STALLED", "No progress after repeated passes."
                    break
            else:
                status, reason = "ACTION_LIMIT", f"Reached max_total_moves={cfg.execution.max_total_moves}."
        except FailsafeTriggered as exc:
            status, reason = "INCOMPLETE", str(exc)

        db.finish_game(
            game_id=gid,
            source="real_gui",
            game_status=status,
            outcome=1 if won else 0,
            total_moves=moves_done,
            foundation_final=fstate.foundation_count,
            hidden_revealed=max(0, init_hidden - fstate.hidden_tableau_count),
            final_state_hash=f"{fstate.zhash:016x}",
            termination_reason=reason,
            model_version=planner.model_version,
            execution_errors=errors,
            experiences=experiences,
            patterns=patterns,
        )
        results.append({"game": g, "game_id": gid, "status": status, "moves": moves_done, "reason": reason})

        if g % train_every == 0:
            exps = db.fetch_experiences(limit=4000, source="real_gui")
            if len(exps) >= 20:
                from training.evaluator import compare_and_maybe_promote

                ver = f"v{len(db.list_models()) + 1}_gui_g{g}"
                cand, cpath = trainer.train_candidate(exps, version=ver, training_games=g, base_bundle=planner.model_bundle)
                promo = compare_and_maybe_promote(
                    db, planner.model_bundle, cand, cpath, list(range(95000, 95030)), draw_mode=draw_mode
                )
                if promo["promoted"]:
                    planner.model_bundle = cand

    return {"source": "real_gui", "completed_games": len(results), "results": results}
