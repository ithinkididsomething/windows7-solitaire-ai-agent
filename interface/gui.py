"""DPI-scaled desktop GUI dashboard for the Windows 7 Solitaire AI Agent."""

from __future__ import annotations

import ctypes
import threading
import time
import tkinter as tk
from tkinter import ttk
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageTk

from config.settings import AgentConfig
from engine.game_state import GameState, Move
from engine.move_generator import generate_legal_moves
from engine.rules import apply_move
from execution.action_executor import ActionExecutor
from execution.mouse_controller import FailsafeTriggered
from execution.move_verifier import verify_move
from perception.screen_capture import (
    bring_window_to_front,
    capture_window,
    enable_dpi_awareness,
    find_solitaire_window,
    has_child_dialog,
    inspect_desktop,
    is_focus_on_allowed_window,
    is_green_felt_board,
    is_win_key_pressed,
    set_window_exclude_from_capture,
)
from perception.state_reconstruction import ReconstructionResult, StateReconstructor
from decision_engine.strategic_planner import StrategicPlanner
from memory.database import MemoryDB
from solver.analytics import GameAnalytics, StateInsight
from solver.anytime_engine import AnytimeEngine, DecisionResult, LatencyBudget
from solver.loop_control import LoopController
from solver.memory import SessionMemory

# Dark emerald / slate palette
BG_DARK = "#0f1715"
BG_PANEL = "#16221f"
BG_CARD = "#1e2e2a"
ACCENT = "#10b981"
ACCENT_AMBER = "#f59e0b"
ACCENT_RED = "#ef4444"
TEXT_PRIMARY = "#f1f5f9"
TEXT_MUTED = "#94a3b8"
BORDER = "#2a3f39"


def _detect_dpi_scale(root: tk.Tk) -> float:
    """Returns Windows DPI scale factor (e.g. 1.0 at 96 DPI, 2.0 at 192 DPI)."""
    try:
        root.update_idletasks()
        hwnd = root.winfo_id()
        dpi = ctypes.windll.user32.GetDpiForWindow(hwnd)
        if dpi > 0:
            return max(1.0, min(3.0, dpi / 96.0))
    except Exception:
        pass
    try:
        px = root.winfo_fpixels("1i")
        if px > 0:
            return max(1.0, min(3.0, px / 96.0))
    except Exception:
        pass
    return 1.0


class SolitaireAgentGUI:
    """Interactive control dashboard for observing, solving, and playing Solitaire."""

    def __init__(self, root: tk.Tk, config: AgentConfig | None = None) -> None:
        self.root = root
        self.config = config or AgentConfig()
        self.scale = _detect_dpi_scale(root)
        # Apply matching Tk font scaling so text is crisp and properly sized on HiDPI displays.
        self.root.tk.call("tk", "scaling", self.scale * (96.0 / 72.0))

        self.root.title("Windows 7 Solitaire AI Agent")
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        win_w = min(sw - self.s(80), self.s(1180))
        win_h = min(sh - self.s(90), self.s(740))
        self.root.geometry(f"{win_w}x{win_h}")
        self.root.minsize(self.s(880), self.s(560))
        self.root.configure(bg=BG_DARK)

        self.reconstructor = StateReconstructor(config=self.config.perception)
        self.engine = AnytimeEngine(
            budget=LatencyBudget(state_update_ms=5.0, move_gen_ms=5.0, eval_ms=10.0, search_ms=55.0, dispatch_ms=20.0),
        )
        self.executor = ActionExecutor(config=self.config.execution)
        self.analytics = GameAnalytics()
        self.memory = SessionMemory()
        self.memory_db = MemoryDB()
        self.strategic_planner = StrategicPlanner(memory_db=self.memory_db, time_budget_ms=55.0)
        self.loop_ctrl = LoopController()

        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._preview_photo: ImageTk.PhotoImage | None = None
        self._last_pil_image: Image.Image | None = None
        self._resize_after_id: str | None = None

        self._last_state: GameState | None = None
        self._last_recon: ReconstructionResult | None = None
        self._last_decision: DecisionResult | None = None

        self.var_algo = tk.StringVar(value=self.config.solver.default_algorithm)
        self.var_draw = tk.IntVar(value=1)
        self._latched_draw_mode: int | None = None
        self.var_status = tk.StringVar(value="Ready — Inspecting desktop")

        self._metric_vars: dict[str, tk.StringVar] = {}
        self._build_styles()
        self._build_layout()
        self.root.after(80, self._enable_capture_exclusion)

        # Perform safe read-only initial inspection shortly after opening.
        self.root.after(250, self.on_inspect)

    def _enable_capture_exclusion(self) -> None:
        """Hides the agent GUI from its own screen-capture computer vision."""
        try:
            self.root.update_idletasks()
            frame_hwnd = int(self.root.wm_frame(), 16)
            ok = set_window_exclude_from_capture(frame_hwnd, True)
            if not ok:
                ok = set_window_exclude_from_capture(self.root.winfo_id(), True)
            if ok:
                self._log("Capture invisibility enabled (WDA_EXCLUDEFROMCAPTURE): GUI is hidden from computer vision.")
            else:
                self._log("Note: Windows refused WDA_EXCLUDEFROMCAPTURE for this window.")
        except Exception as exc:
            self._log(f"Note: Could not enable capture invisibility ({exc}).")

    def s(self, value: int) -> int:
        """Scales a logical pixel value for the active monitor DPI."""
        return max(1, int(round(value * self.scale)))

    def _build_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=BG_DARK)
        style.configure("Panel.TFrame", background=BG_PANEL)
        style.configure("TLabel", background=BG_DARK, foreground=TEXT_PRIMARY, font=("Segoe UI", 10))
        style.configure("Panel.TLabel", background=BG_PANEL, foreground=TEXT_PRIMARY, font=("Segoe UI", 10))
        style.configure(
            "TCombobox",
            fieldbackground=BG_CARD,
            background=BG_CARD,
            foreground=TEXT_PRIMARY,
            arrowcolor=TEXT_PRIMARY,
            bordercolor=BORDER,
            padding=self.s(4),
            font=("Segoe UI", 10),
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", BG_CARD)],
            foreground=[("readonly", TEXT_PRIMARY)],
        )

    def _build_layout(self) -> None:
        pad = self.s(10)
        # Top header bar
        header = tk.Frame(self.root, bg=BG_PANEL, highlightbackground=BORDER, highlightthickness=1)
        header.pack(fill="x", padx=pad, pady=(pad, self.s(6)))

        title_box = tk.Frame(header, bg=BG_PANEL)
        title_box.pack(side="left", padx=self.s(14), pady=self.s(10))
        tk.Label(
            title_box,
            text="♠  WINDOWS 7 SOLITAIRE AI AGENT",
            bg=BG_PANEL,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 13, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_box,
            text="Autonomous Klondike Perception • Rule Validation • Strategic Search",
            bg=BG_PANEL,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        self.status_pill = tk.Label(
            header,
            textvariable=self.var_status,
            bg="#064e3b",
            fg="#a7f3d0",
            font=("Segoe UI", 9, "bold"),
            padx=self.s(12),
            pady=self.s(6),
        )
        self.status_pill.pack(side="right", padx=self.s(14))

        # Controls toolbar
        toolbar = tk.Frame(self.root, bg=BG_PANEL, highlightbackground=BORDER, highlightthickness=1)
        toolbar.pack(fill="x", padx=pad, pady=(0, self.s(6)))

        btn_frame = tk.Frame(toolbar, bg=BG_PANEL)
        btn_frame.pack(side="left", padx=self.s(10), pady=self.s(8))

        self._make_button(btn_frame, "Inspect", self.on_inspect, bg=BG_CARD, fg=TEXT_PRIMARY).pack(side="left", padx=self.s(4))
        self._make_button(btn_frame, "Analyse Live", self.on_analyse, bg=ACCENT, fg="#042f2e").pack(side="left", padx=self.s(4))
        self._make_button(btn_frame, "Step Move", self.on_step, bg=ACCENT_AMBER, fg="#451a03").pack(side="left", padx=self.s(4))
        self.btn_autoplay = self._make_button(btn_frame, "Autoplay", self.on_autoplay, bg="#22c55e", fg="#052e16")
        self.btn_autoplay.pack(side="left", padx=self.s(4))
        self.btn_stop = self._make_button(btn_frame, "Stop", self.on_stop, bg=ACCENT_RED, fg="#ffffff")
        self.btn_stop.pack(side="left", padx=self.s(4))
        self.btn_stop.configure(state="disabled")

        opt_frame = tk.Frame(toolbar, bg=BG_PANEL)
        opt_frame.pack(side="right", padx=self.s(12), pady=self.s(8))

        tk.Label(opt_frame, text="Algorithm:", bg=BG_PANEL, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(side="left", padx=(0, self.s(4)))
        algo_cb = ttk.Combobox(
            opt_frame,
            textvariable=self.var_algo,
            values=["best_first", "astar", "beam", "iddfs"],
            state="readonly",
            width=12,
            font=("Segoe UI", 9),
        )
        algo_cb.pack(side="left", padx=(0, self.s(12)))

        tk.Label(opt_frame, text="Draw:", bg=BG_PANEL, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(side="left", padx=(0, self.s(4)))
        draw_cb = ttk.Combobox(
            opt_frame,
            textvariable=self.var_draw,
            values=[1, 3],
            state="readonly",
            width=4,
            font=("Segoe UI", 9),
        )
        draw_cb.bind("<<ComboboxSelected>>", lambda _e: setattr(self, "_latched_draw_mode", self.var_draw.get()))
        draw_cb.pack(side="left")

        # Responsive main split using PanedWindow so maximizing scales cleanly
        main_pane = tk.PanedWindow(
            self.root,
            orient="horizontal",
            bg=BG_DARK,
            sashwidth=self.s(6),
            sashrelief="flat",
            bd=0,
        )
        main_pane.pack(fill="both", expand=True, padx=pad, pady=(0, pad))

        # Left column: Board preview + Activity log
        left_col = tk.Frame(main_pane, bg=BG_DARK)
        main_pane.add(left_col, stretch="always", minsize=self.s(460))

        preview_card = tk.Frame(left_col, bg=BG_PANEL, highlightbackground=BORDER, highlightthickness=1)
        preview_card.pack(fill="both", expand=True, pady=(0, self.s(6)))
        tk.Label(
            preview_card,
            text="LIVE BOARD PREVIEW",
            bg=BG_PANEL,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=self.s(12), pady=(self.s(8), self.s(4)))

        self.canvas = tk.Canvas(preview_card, bg="#0d261a", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=self.s(10), pady=(0, self.s(10)))
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.create_text(
            self.s(260),
            self.s(160),
            text="Click 'Analyse Live' to inspect your open Solitaire board.",
            fill=TEXT_MUTED,
            font=("Segoe UI", 10),
            tags="placeholder",
        )

        # Log panel
        log_card = tk.Frame(left_col, bg=BG_PANEL, height=self.s(185), highlightbackground=BORDER, highlightthickness=1)
        log_card.pack(fill="x")
        log_card.pack_propagate(False)
        tk.Label(
            log_card,
            text="ACTIVITY LOG",
            bg=BG_PANEL,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=self.s(12), pady=(self.s(6), self.s(2)))
        self.log_text = tk.Text(
            log_card,
            bg="#0b1210",
            fg="#cbd5e1",
            insertbackground=TEXT_PRIMARY,
            relief="flat",
            font=("Consolas", 9),
            wrap="word",
            state="disabled",
            padx=self.s(6),
            pady=self.s(4),
        )
        self.log_text.pack(fill="both", expand=True, padx=self.s(10), pady=(0, self.s(8)))

        # Right column: Metrics + Planned Moves
        right_col = tk.Frame(main_pane, bg=BG_DARK)
        main_pane.add(right_col, stretch="never", minsize=self.s(360), width=self.s(390))

        metrics_card = tk.Frame(right_col, bg=BG_PANEL, highlightbackground=BORDER, highlightthickness=1)
        metrics_card.pack(fill="x", pady=(0, self.s(6)))
        tk.Label(
            metrics_card,
            text="BOARD & DATA ANALYSIS",
            bg=BG_PANEL,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=self.s(12), pady=(self.s(8), self.s(6)))

        grid = tk.Frame(metrics_card, bg=BG_PANEL)
        grid.pack(fill="x", padx=self.s(8), pady=(0, self.s(8)))
        metric_defs = [
            ("foundations", "Foundations"),
            ("hidden", "Hidden Cards"),
            ("knowledge", "Knowledge Known"),
            ("info_gain", "Info Gain Score"),
            ("unseen_rb", "Unseen (R / B)"),
            ("safe_found", "Safe → Found"),
            ("legal", "Legal Moves"),
            ("explored", "States Explored"),
            ("time", "Decision Time"),
            ("guaranteed", "Draws No Prog"),
            ("memory_games", "Memory (G / Pat)"),
            ("model_ver", "Active Model"),
        ]
        for idx, (key, label) in enumerate(metric_defs):
            r, c = divmod(idx, 2)
            box = tk.Frame(grid, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
            box.grid(row=r, column=c, sticky="nsew", padx=self.s(3), pady=self.s(3))
            grid.columnconfigure(c, weight=1)
            var = tk.StringVar(value="—")
            self._metric_vars[key] = var
            tk.Label(box, text=label, bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 8)).pack(
                anchor="w", padx=self.s(8), pady=(self.s(4), 0)
            )
            tk.Label(box, textvariable=var, bg=BG_CARD, fg=TEXT_PRIMARY, font=("Segoe UI", 11, "bold")).pack(
                anchor="w", padx=self.s(8), pady=(0, self.s(4))
            )

        # Planned moves list
        moves_card = tk.Frame(right_col, bg=BG_PANEL, highlightbackground=BORDER, highlightthickness=1)
        moves_card.pack(fill="both", expand=True)
        tk.Label(
            moves_card,
            text="PLANNED MOVES",
            bg=BG_PANEL,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=self.s(12), pady=(self.s(8), self.s(4)))

        list_wrap = tk.Frame(moves_card, bg=BG_PANEL)
        list_wrap.pack(fill="both", expand=True, padx=self.s(10), pady=(0, self.s(10)))

        scrollbar = tk.Scrollbar(list_wrap)
        scrollbar.pack(side="right", fill="y")

        self.moves_list = tk.Listbox(
            list_wrap,
            bg="#0b1210",
            fg="#e2e8f0",
            selectbackground=ACCENT,
            selectforeground="#042f2e",
            relief="flat",
            font=("Segoe UI", 9),
            yscrollcommand=scrollbar.set,
            activestyle="none",
        )
        self.moves_list.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.moves_list.yview)

    def _make_button(self, parent: tk.Widget, text: str, command: Callable[[], None], bg: str, fg: str) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=bg,
            activeforeground=fg,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=self.s(12),
            pady=self.s(6),
            cursor="hand2",
            bd=0,
        )

    def _set_status(self, text: str, color: str = "#064e3b", fg: str = "#a7f3d0") -> None:
        self.root.after(0, lambda: (self.var_status.set(text), self.status_pill.configure(bg=color, fg=fg)))

    def _log(self, msg: str) -> None:
        def append() -> None:
            self.log_text.configure(state="normal")
            self.log_text.insert("end", msg + "\n")
            self.log_text.see("end")
            self.log_text.configure(state="disabled")

        self.root.after(0, append)

    def _update_metrics(
        self,
        state: GameState | None,
        legal_count: int,
        decision: DecisionResult | None,
        insight: StateInsight | None = None,
    ) -> None:
        def apply() -> None:
            if state is not None:
                self._metric_vars["foundations"].set(f"{state.foundation_count} / 52")
                self._metric_vars["hidden"].set(str(state.hidden_tableau_count))
            if insight is not None:
                self._metric_vars["knowledge"].set(f"{insight.known_count}/52 ({insight.known_ratio * 100:.0f}%)")
                self._metric_vars["info_gain"].set(f"{insight.info_gain_estimate:.1f}")
                self._metric_vars["unseen_rb"].set(f"{insight.unseen_red}R / {insight.unseen_black}B")
                self._metric_vars["safe_found"].set(str(insight.safe_foundation_moves))
            self._metric_vars["legal"].set(str(legal_count))
            if decision is not None:
                self._metric_vars["explored"].set(f"{decision.search_states:,}")
                self._metric_vars["time"].set(f"{decision.decision_time_ms:.1f}ms")
                self._metric_vars["guaranteed"].set(str(self.memory.draws_since_progress))
            try:
                ms = self.memory_db.stats_summary()
                self._metric_vars["memory_games"].set(f"{ms['games_recorded']} / {ms['patterns_learned']}")
                self._metric_vars["model_ver"].set(str(ms["active_model_version"])[:14])
            except Exception:
                pass

            self.moves_list.delete(0, "end")
            cands = decision.ranked_moves if decision else []
            if not cands:
                self.moves_list.insert("end", "No moves planned.")
            else:
                for c in cands:
                    self.moves_list.insert("end", f"#{c.rank} [{c.score:.1f}] {c.move_str}")

        self.root.after(0, apply)

    def _on_canvas_resize(self, _event: tk.Event) -> None:
        if self._resize_after_id is not None:
            self.root.after_cancel(self._resize_after_id)
        self._resize_after_id = self.root.after(40, self._redraw_preview)

    def _redraw_preview(self) -> None:
        self._resize_after_id = None
        cw = max(100, self.canvas.winfo_width())
        ch = max(100, self.canvas.winfo_height())
        if self._last_pil_image is None:
            self.canvas.coords("placeholder", cw // 2, ch // 2)
            return
        iw, ih = self._last_pil_image.size
        scale = min((cw - 8) / max(1, iw), (ch - 8) / max(1, ih))
        nw = max(1, int(iw * scale))
        nh = max(1, int(ih * scale))
        resized = self._last_pil_image.resize((nw, nh), Image.Resampling.LANCZOS)
        self._preview_photo = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._preview_photo, anchor="center")

    def _show_bgr_image(self, image_bgr: np.ndarray, recon: ReconstructionResult | None = None) -> None:
        img = image_bgr.copy()
        if recon is not None:
            b = recon.board
            for box in (b.stock_box, b.waste_box):
                cv2.rectangle(img, (box.x, box.y), (box.x2, box.y2), (248, 189, 56), 3)
            for box in b.foundation_boxes:
                cv2.rectangle(img, (box.x, box.y), (box.x2, box.y2), (129, 185, 16), 3)
            for col_cards in b.tableau_cards:
                for cbox in col_cards:
                    cv2.rectangle(img, (cbox.x, cbox.y), (cbox.x2, cbox.y2), (11, 158, 245), 2)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self._last_pil_image = Image.fromarray(rgb)
        self.root.after(0, self._redraw_preview)

    def _run_bg(self, target: Callable[[], None]) -> None:
        if self._worker is not None and self._worker.is_alive():
            self._log("A task is already running. Wait or click Stop.")
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=target, daemon=True)
        self._worker.start()

    def on_inspect(self) -> None:
        def work() -> None:
            self._set_status("Inspecting desktop…", "#1e3a5f", "#bae6fd")
            report = inspect_desktop(self.config.perception)
            self._log("=== Desktop Inspection ===")
            for line in report.summary().splitlines():
                self._log(line)
            if report.solitaire_open and not report.is_minimized:
                self._set_status("Solitaire detected & visible", "#064e3b", "#a7f3d0")
            elif report.solitaire_open:
                self._set_status("Solitaire minimized", "#78350f", "#fde68a")
            else:
                self._set_status("Solitaire not open", "#7f1d1d", "#fecaca")

        self._run_bg(work)

    def on_analyse(self) -> None:
        def work() -> None:
            self._set_status("Observing board…", "#1e3a5f", "#bae6fd")
            report = inspect_desktop(self.config.perception)
            if not report.solitaire_open or report.is_minimized or report.window is None:
                self._log("Cannot analyse: Solitaire window is not visible.")
                self._set_status("Solitaire not visible", "#7f1d1d", "#fecaca")
                return

            win = report.window
            img = capture_window(win)
            self._set_status("Reconstructing state…", "#1e3a5f", "#bae6fd")
            recon = self.reconstructor.reconstruct(
                img,
                origin_x=win.client_rect.left,
                origin_y=win.client_rect.top,
                draw_mode=self._latched_draw_mode or self.var_draw.get(),
                previous_state=self._last_state,
            )
            if recon.board.draw_mode_hint == 3:
                self._latched_draw_mode = 3
                self.root.after(0, lambda: self.var_draw.set(3))
            self._last_recon = recon
            self._last_state = recon.state
            self._show_bgr_image(img, recon)

            legal = generate_legal_moves(recon.state, allow_foundation_rollback=self.config.solver.allow_foundation_rollback)
            insight = self.analytics.record(recon.state)
            self._set_status("Searching (<100ms)…", "#78350f", "#fde68a")
            decision = self.engine.decide_from_game_state(recon.state, top_k=5)
            self._last_decision = decision
            self.memory.record_state(decision.state_id, recon.state.waste[-1] if recon.state.waste else None)
            self._update_metrics(recon.state, len(legal), decision, insight)

            self._log(
                f"=== Live Analysis ({decision.decision_time_ms:.1f}ms, depth={decision.search_depth}, "
                f"states={decision.search_states}, dups={decision.duplicates_rejected}) ==="
            )
            for line in insight.summary().splitlines():
                self._log("  " + line)
            for c in decision.ranked_moves[:3]:
                self._log(f"  #{c.rank} [{c.score:.1f} conf={c.confidence:.2f}] {c.move_str} — {c.reason}")
            for w in recon.warnings[:6]:
                self._log(f"  ! {w}")
            if len(recon.warnings) > 6:
                self._log(f"  ! ... ({len(recon.warnings) - 6} more warnings)")

            self._set_status(
                f"Ready ({decision.decision_time_ms:.0f}ms)" if decision.selected_move else "No winning path",
                "#064e3b",
                "#a7f3d0",
            )

        self._run_bg(work)

    def on_step(self) -> None:
        def work() -> None:
            if self._last_state is None or self._last_recon is None or self._last_decision is None or self._last_decision.selected_move is None:
                self._log("Run 'Analyse Live' first to inspect the board and plan a move.")
                return
            win = find_solitaire_window(self.config.perception)
            if win is None:
                self._log("Solitaire window is not open.")
                return
            if win.is_minimized:
                bring_window_to_front(win, maximize=True)
                time.sleep(0.30)
                win = find_solitaire_window(self.config.perception)
                if win is None or win.is_minimized:
                    self._log("Could not restore Solitaire window.")
                    return

            move = self._last_decision.selected_move
            self._set_status("Executing move…", "#78350f", "#fde68a")
            self._log(f"Executing: {move.describe()}")
            try:
                bring_window_to_front(win)
                time.sleep(0.18)
                before_img = capture_window(win)
                expected = apply_move(self._last_state, move)
                outcome = self.executor.execute(self._last_state, move, self._last_recon)
                if not outcome.issued:
                    self._log(f"Refused: {outcome.reason}")
                    self._set_status("Move refused", "#7f1d1d", "#fecaca")
                    return
                after_img = capture_window(win)
                after_recon = self.reconstructor.reconstruct(
                    after_img,
                    origin_x=win.client_rect.left,
                    origin_y=win.client_rect.top,
                    draw_mode=self._last_state.draw_mode,
                    previous_state=expected,
                )
                ver = verify_move(expected, after_recon.state, before_img, after_img)
                self._log(f"Verification: {ver.summary()}")
                self._last_recon = after_recon
                self._last_state = after_recon.state
                self._show_bgr_image(after_img, after_recon)
                self._set_status(
                    "Verified" if ver.verified else "Replanning needed",
                    "#064e3b" if ver.verified else "#7f1d1d",
                    "#a7f3d0",
                )
            except FailsafeTriggered as exc:
                self._log(f"FAILSAFE ABORT: {exc}")
                self._set_status("Failsafe aborted", "#7f1d1d", "#fecaca")

        self._run_bg(work)

    def on_autoplay(self) -> None:
        self.btn_autoplay.configure(state="disabled")
        self.btn_stop.configure(state="normal")

        def work() -> None:
            try:
                self.memory.reset()
                self.loop_ctrl.reset()
                self.strategic_planner.reset_game()
                self.strategic_planner.load_active_model()
                gui_game_id: str | None = None
                gui_init_hidden = 0
                gui_experiences: list[dict] = []
                gui_patterns: list[tuple[str, str]] = []
                gui_term_status = "INCOMPLETE"
                gui_term_reason = "Stopped by user"
                gui_won = False
                gui_errors = 0
                visited_zhashes: set[int] = set()
                played_move_sigs: set[tuple[int, int, int, int]] = set()
                self._log("=== Autoplay started (fast template mode + anti-ping-pong + loop guard) ===")
                win0 = find_solitaire_window(self.config.perception)
                allowed_hwnds: set[int] = set()
                try:
                    allowed_hwnds.add(int(self.root.wm_frame(), 16))
                    allowed_hwnds.add(int(self.root.winfo_id()))
                except Exception:
                    pass
                if win0 is not None:
                    allowed_hwnds.add(int(win0.hwnd))
                    bring_window_to_front(win0, maximize=True)
                    time.sleep(0.25)
                consecutive_replans = 0
                occluded_streak = 0
                moves_done = 0
                cached_img: np.ndarray | None = None
                cached_recon: ReconstructionResult | None = None
                last_seen_state_id: str = ""
                same_state_streak: int = 0
                while not self._stop_event.is_set() and moves_done < self.config.execution.max_total_moves:
                    turn_start = time.perf_counter()
                    # Immediate user-interrupt guard: Windows key or Alt+Tab / window switch
                    if is_win_key_pressed():
                        self._log("STOPPED: Windows key pressed.")
                        self._set_status("Stopped: Win key", "#78350f", "#fde68a")
                        break
                    if allowed_hwnds and not is_focus_on_allowed_window(allowed_hwnds):
                        self._log("STOPPED: Active window/tab changed away from Solitaire.")
                        self._set_status("Stopped: focus changed", "#78350f", "#fde68a")
                        break
                    win = find_solitaire_window(self.config.perception)
                    if win is None:
                        self._log("Solitaire window closed. Stopping.")
                        break
                    allowed_hwnds.add(int(win.hwnd))
                    if win.is_minimized:
                        self._log("Solitaire was minimized — restoring & maximizing…")
                        bring_window_to_front(win, maximize=True)
                        time.sleep(0.30)
                        win = find_solitaire_window(self.config.perception)
                        if win is None or win.is_minimized:
                            self._log("Could not restore Solitaire window. Stopping.")
                            break
                        cached_img = None
                        cached_recon = None
                    if has_child_dialog(win.pid):
                        self._log("WINDOWS 7 SOLITAIRE DIALOG DETECTED (e.g. No more useful moves). Stopping.")
                        self._set_status("Win7 dialog — stopped", "#78350f", "#fde68a")
                        break

                    if cached_img is not None and cached_recon is not None:
                        before_img = cached_img
                        recon = cached_recon
                        cached_img = None
                        cached_recon = None
                    else:
                        # Solitaire is already brought to front; disable slow PrintWindow fallback during autoplay.
                        before_img = capture_window(win, allow_printwindow_fallback=False)
                        if not is_green_felt_board(before_img):
                            occluded_streak += 1
                            if occluded_streak >= 6:
                                self._log("STOPPED: Solitaire board remained occluded by another window.")
                                self._set_status("Stopped: board occluded", "#78350f", "#fde68a")
                                break
                            self._log("Solitaire temporarily occluded — pausing without clicking…")
                            time.sleep(0.30)
                            continue
                        occluded_streak = 0
                        recon = self.reconstructor.reconstruct(
                            before_img,
                            origin_x=win.client_rect.left,
                            origin_y=win.client_rect.top,
                            draw_mode=self._latched_draw_mode or self.var_draw.get(),
                            previous_state=self._last_state,
                            fast_mode=True,
                        )
                        if recon.board.draw_mode_hint == 3:
                            self._latched_draw_mode = 3
                            self.root.after(0, lambda: self.var_draw.set(3))
                    self._last_recon = recon
                    self._last_state = recon.state
                    self._show_bgr_image(before_img, recon)

                    if recon.state.is_won:
                        gui_won = True
                        gui_term_status = "WON"
                        gui_term_reason = "All 4 foundations complete."
                        self._log("GAME WON!")
                        self._set_status("Game won!", "#064e3b", "#a7f3d0")
                        break

                    if gui_game_id is None:
                        from engine.fast_state import from_game_state as _fgs
                        _fs0 = _fgs(recon.state)
                        gui_init_hidden = _fs0.hidden_tableau_count
                        try:
                            gui_game_id = self.memory_db.start_game(
                                source="real_gui",
                                draw_mode=recon.state.draw_mode,
                                model_version=self.strategic_planner.model_version,
                                initial_state_hash=f"{_fs0.zhash:016x}",
                            )
                        except Exception:
                            gui_game_id = None

                    legal = generate_legal_moves(recon.state, allow_foundation_rollback=self.config.solver.allow_foundation_rollback)
                    insight = self.analytics.record(recon.state)
                    decision = self.engine.decide_from_game_state(
                        recon.state,
                        top_k=max(5, len(legal)),
                        avoid_hashes=visited_zhashes,
                        played_move_sigs=played_move_sigs,
                    )
                    visited_zhashes.add(int(decision.state_id, 16))
                    self._last_decision = decision
                    self.memory.record_state(
                        decision.state_id,
                        recon.state.waste[-1] if recon.state.waste else None,
                    )
                    self._update_metrics(recon.state, len(legal), decision, insight)

                    loop_reason = self.memory.should_stop_for_loop(decision.state_id)
                    if decision.state_id == last_seen_state_id:
                        same_state_streak += 1
                    else:
                        last_seen_state_id = decision.state_id
                        same_state_streak = 1
                    if same_state_streak >= 6:
                        self._log(f"DEFEAT / STUCK: Identical state {decision.state_id[:8]} repeated {same_state_streak}x consecutively. Stopping.")
                        self._set_status("Stuck — stopped", "#7f1d1d", "#fecaca")
                        break
                    if self.memory.draws_since_progress >= 28:
                        self._log(f"DEFEAT / NO PROGRESS: {self.memory.draws_since_progress} consecutive stock draws with no playable moves. Stopping.")
                        self._set_status("No moves — stopped", "#7f1d1d", "#fecaca")
                        break
                    if loop_reason is not None:
                        # Log the cycle warning while still allowing valid full stock passes.
                        self._log(f"  [LOOP INFO] {loop_reason}")

                    if insight.newly_revealed:
                        self._log(f"  NEWLY REVEALED: {', '.join(insight.newly_revealed)}")
                    chosen_cand = decision.ranked_moves[0] if decision.ranked_moves else None
                    if chosen_cand is None:
                        self._log("No viable moves found. Stopping.")
                        self._set_status("No path found", "#7f1d1d", "#fecaca")
                        break

                    similar, sim_reason = self.loop_ctrl.is_similar_to_recent(chosen_cand.move, window=12)
                    if similar:
                        # Never escape a loop by pulling cards back from foundation, picking a -500 revisit move,
                        # or doing another pointless sideways tableau shuffle.
                        safe_pool = [
                            c for c in decision.ranked_moves
                            if c.move.kind != 4
                            and c.risk_penalty < 400.0
                            and not (c.move.kind == 0 and not c.move.reveals_hidden and c.immediate_score < 0.0)
                        ]
                        alt = self.loop_ctrl.select_loop_breaking_move(safe_pool, window=12)
                        if alt is not None:
                            self._log(f"  LOOP BREAKER ({sim_reason}) -> #{alt.rank}: {alt.move_str}")
                            chosen_cand = alt
                        elif chosen_cand.move.kind == 0 and not chosen_cand.move.reveals_hidden:
                            draw_alt = next((c for c in decision.ranked_moves if c.move.kind in (5, 6)), None)
                            if draw_alt is not None:
                                self._log(f"  LOOP BREAKER ({sim_reason}) -> draw instead of sideways shuffle")
                                chosen_cand = draw_alt
                            else:
                                self._log(f"STUCK IN TABLEAU CYCLE ({sim_reason}). Stopping safely.")
                                self._set_status("Loop stopped", "#7f1d1d", "#fecaca")
                                break
                        elif chosen_cand.move.kind in (5, 6):
                            # Keep playing draws until Win7 Solitaire pops up its native dialog.
                            pass

                    from engine.fast_state import fast_move_to_move, from_game_state
                    move = fast_move_to_move(from_game_state(recon.state), chosen_cand.move, game_state=recon.state)
                    conf = chosen_cand.confidence
                    expected = apply_move(recon.state, move)
                    outcome = self.executor.execute(recon.state, move, recon)
                    if not outcome.issued:
                        self._log(f"Stopped: {outcome.reason}")
                        break

                    self.memory.record_move(
                        decision.state_id,
                        move.kind,
                        move.describe(),
                        decision.decision_time_ms,
                        decision.search_states,
                        conf,
                    )
                    moves_done += 1
                    after_img = capture_window(win, allow_printwindow_fallback=False)
                    after_recon = self.reconstructor.reconstruct(
                        after_img,
                        origin_x=win.client_rect.left,
                        origin_y=win.client_rect.top,
                        draw_mode=recon.state.draw_mode,
                        previous_state=expected,
                        fast_mode=True,
                    )
                    ver = verify_move(expected, after_recon.state, before_img, after_img)
                    turn_ms = (time.perf_counter() - turn_start) * 1000.0
                    self._log(
                        f"[{moves_done}] (think={decision.decision_time_ms:.1f}ms, turn={turn_ms:.0f}ms) {move.describe()}"
                    )
                    self._log("  " + ver.summary())
                    if ver.verified:
                        consecutive_replans = 0
                        # Only record moves in loop_ctrl & novel-move set once execution is verified on screen!
                        self.loop_ctrl.record_move(chosen_cand.move)
                        cm = chosen_cand.move
                        if cm.kind not in (5, 6):
                            played_move_sigs.add((cm.kind, cm.src, cm.dst, cm.card_id))
                        if gui_game_id is not None:
                            try:
                                from engine.fast_state import from_game_state as _fgs
                                from learning.features import ACTION_TYPE_NAMES, extract_action_features, extract_state_features, pattern_signature
                                _fs_cur = _fgs(recon.state)
                                gui_patterns.append((pattern_signature(_fs_cur, cm), ACTION_TYPE_NAMES.get(cm.kind, "OTHER")))
                                self.memory_db.record_decision(
                                    game_id=gui_game_id,
                                    decision_number=moves_done,
                                    state_hash=decision.state_id,
                                    state_features=[float(x) for x in extract_state_features(_fs_cur).tolist()],
                                    legal_moves=len(legal),
                                    ranked_candidates=[c.to_dict() for c in decision.ranked_moves[:5]],
                                    selected_action=move.describe(),
                                    action_value=float(chosen_cand.score),
                                    estimated_win_probability=float(max(0.0, min(1.0, chosen_cand.confidence))),
                                    search_depth=decision.search_depth,
                                    nodes_explored=decision.search_states,
                                    decision_latency_ms=decision.decision_time_ms,
                                    actual_result="VERIFIED",
                                )
                            except Exception:
                                pass
                        self._last_state = after_recon.state
                        # Reuse the already-captured & reconstructed post-move state next turn!
                        cached_img = after_img
                        cached_recon = after_recon
                    else:
                        consecutive_replans += 1
                        gui_errors += 1
                        self._last_state = None
                        if consecutive_replans >= self.config.execution.max_consecutive_replans:
                            gui_term_status = "AUTOMATION_ERROR"
                            gui_term_reason = "Exceeded verification mismatch limit."
                            self._log("Too many consecutive mismatches. Stopping safely.")
                            self._set_status("Stopped: mismatch limit", "#7f1d1d", "#fecaca")
                            break
            except FailsafeTriggered as exc:
                self._log(f"FAILSAFE ABORT: {exc}")
                self._set_status("Failsafe aborted", "#7f1d1d", "#fecaca")
            except Exception as exc:
                self._log(f"AUTOPLAY ERROR: {type(exc).__name__}: {exc}")
                self._set_status("Stopped: error", "#7f1d1d", "#fecaca")
            finally:
                if gui_game_id is not None and self._last_state is not None:
                    try:
                        from engine.fast_state import from_game_state as _fgs
                        _fend = _fgs(self._last_state)
                        self.memory_db.finish_game(
                            game_id=gui_game_id,
                            source="real_gui",
                            game_status=gui_term_status,
                            outcome=1 if gui_won else 0,
                            total_moves=moves_done,
                            foundation_final=self._last_state.foundation_count,
                            hidden_revealed=max(0, gui_init_hidden - _fend.hidden_tableau_count),
                            final_state_hash=f"{_fend.zhash:016x}",
                            termination_reason=gui_term_reason,
                            model_version=self.strategic_planner.model_version,
                            execution_errors=gui_errors,
                            experiences=gui_experiences,
                            patterns=gui_patterns,
                        )
                    except Exception:
                        pass
                def _restore_btns() -> None:
                    try:
                        self.btn_autoplay.configure(state="normal")
                        self.btn_stop.configure(state="disabled")
                    except tk.TclError:
                        pass
                try:
                    self.root.after(0, _restore_btns)
                except tk.TclError:
                    pass

        self._run_bg(work)

    def on_stop(self) -> None:
        self._stop_event.set()
        self._log("Stop requested — finishing current step.")
        self._set_status("Stopping…", "#78350f", "#fde68a")


def launch_gui(config: AgentConfig | None = None) -> int:
    # Enable Per-Monitor V2 DPI awareness BEFORE creating the Tk root window
    # so fonts, padding, and screen coordinates share one consistent scale.
    enable_dpi_awareness()
    root = tk.Tk()
    SolitaireAgentGUI(root, config=config)
    root.mainloop()
    return 0
