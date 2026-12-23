"""Structured 4-layer SQLite persistent memory for the Solitaire AI Agent.

Layers:
  1. WorkingMemory   — volatile per-game observable state, plan, and recent trajectory.
  2. EpisodeMemory   — full completed game traces (`games`, `decisions`, `observations`).
  3. StrategicMemory — statistical pattern outcomes (`strategic_patterns`), never hard rules.
  4. ModelMemory     — versioned policy/value model registry with promotion & rollback.

All records tag `source` strictly as `'real_gui'` or `'simulation'` so real Windows 7
Solitaire gameplay and simulated training deals are never silently conflated.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config.settings import BASE_DIR

DEFAULT_DB_PATH = BASE_DIR / "data" / "solitaire_ai.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS games (
    game_id TEXT PRIMARY KEY,
    source TEXT NOT NULL CHECK(source IN ('real_gui', 'simulation')),
    started_at REAL NOT NULL,
    finished_at REAL,
    draw_mode INTEGER NOT NULL,
    scoring_mode TEXT NOT NULL DEFAULT 'standard',
    game_status TEXT NOT NULL,
    outcome INTEGER,
    total_moves INTEGER NOT NULL DEFAULT 0,
    score INTEGER,
    hidden_revealed INTEGER NOT NULL DEFAULT 0,
    foundation_final INTEGER NOT NULL DEFAULT 0,
    execution_errors INTEGER NOT NULL DEFAULT 0,
    model_version TEXT NOT NULL,
    initial_state_hash TEXT NOT NULL,
    final_state_hash TEXT,
    termination_reason TEXT,
    UNIQUE(game_id)
);

CREATE TABLE IF NOT EXISTS decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    decision_number INTEGER NOT NULL,
    state_hash TEXT NOT NULL,
    state_features TEXT NOT NULL,
    legal_moves INTEGER NOT NULL,
    ranked_candidates TEXT NOT NULL,
    selected_action TEXT NOT NULL,
    action_value REAL NOT NULL,
    estimated_win_probability REAL NOT NULL,
    search_depth INTEGER NOT NULL,
    nodes_explored INTEGER NOT NULL,
    decision_latency_ms REAL NOT NULL,
    actual_result TEXT,
    FOREIGN KEY(game_id) REFERENCES games(game_id) ON DELETE CASCADE,
    UNIQUE(game_id, decision_number)
);

CREATE TABLE IF NOT EXISTS observations (
    observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    decision_id INTEGER,
    card_identity TEXT NOT NULL,
    card_position TEXT NOT NULL,
    recognition_confidence REAL NOT NULL,
    verification_status TEXT NOT NULL,
    image_reference TEXT,
    observation_timestamp REAL NOT NULL,
    FOREIGN KEY(game_id) REFERENCES games(game_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS experience (
    experience_id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    source TEXT NOT NULL CHECK(source IN ('real_gui', 'simulation')),
    state_features TEXT NOT NULL,
    candidate_action_features TEXT NOT NULL,
    selected_action INTEGER NOT NULL,
    final_reward REAL NOT NULL,
    estimated_return REAL NOT NULL,
    search_visit_statistics TEXT NOT NULL,
    model_version TEXT NOT NULL,
    priority REAL NOT NULL DEFAULT 1.0,
    created_at REAL NOT NULL,
    FOREIGN KEY(game_id) REFERENCES games(game_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS strategic_patterns (
    pattern_id INTEGER PRIMARY KEY AUTOINCREMENT,
    pattern_signature TEXT NOT NULL,
    action_type TEXT NOT NULL,
    occurrence_count INTEGER NOT NULL DEFAULT 0,
    success_count INTEGER NOT NULL DEFAULT 0,
    failure_count INTEGER NOT NULL DEFAULT 0,
    estimated_value REAL NOT NULL DEFAULT 0.5,
    confidence REAL NOT NULL DEFAULT 0.0,
    supporting_games TEXT NOT NULL DEFAULT '[]',
    last_updated REAL NOT NULL,
    UNIQUE(pattern_signature, action_type)
);

CREATE TABLE IF NOT EXISTS model_versions (
    model_id INTEGER PRIMARY KEY AUTOINCREMENT,
    version TEXT NOT NULL UNIQUE,
    training_games INTEGER NOT NULL,
    training_timestamp REAL NOT NULL,
    win_rate REAL NOT NULL,
    validation_score REAL NOT NULL,
    model_path TEXT NOT NULL,
    promotion_status TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_decisions_state_hash ON decisions(state_hash);
CREATE INDEX IF NOT EXISTS idx_decisions_game_id ON decisions(game_id);
CREATE INDEX IF NOT EXISTS idx_experience_game_id ON experience(game_id);
CREATE INDEX IF NOT EXISTS idx_experience_source ON experience(source);
CREATE INDEX IF NOT EXISTS idx_experience_priority ON experience(priority DESC);
CREATE INDEX IF NOT EXISTS idx_patterns_sig ON strategic_patterns(pattern_signature);
CREATE INDEX IF NOT EXISTS idx_games_source_status ON games(source, game_status);
"""


@dataclass
class WorkingMemory:
    """Layer 1: volatile working state for the currently active game only."""

    game_id: str = ""
    source: str = "real_gui"
    draw_mode: int = 1
    move_number: int = 0
    initial_hidden: int = 0
    last_state_hash: str = ""
    last_action: str = ""
    visited_hashes: set[int] = field(default_factory=set)
    played_move_sigs: set[tuple[int, int, int, int]] = field(default_factory=set)
    pending_experiences: list[dict[str, Any]] = field(default_factory=list)
    pending_patterns: list[tuple[str, str]] = field(default_factory=list)
    decision_rewards: list[float] = field(default_factory=list)
    execution_errors: int = 0

    def reset(self, game_id: str, source: str, draw_mode: int, initial_hidden: int = 21) -> None:
        self.game_id = game_id
        self.source = source
        self.draw_mode = draw_mode
        self.move_number = 0
        self.initial_hidden = initial_hidden
        self.last_state_hash = ""
        self.last_action = ""
        self.visited_hashes.clear()
        self.played_move_sigs.clear()
        self.pending_experiences.clear()
        self.pending_patterns.clear()
        self.decision_rewards.clear()
        self.execution_errors = 0


def _wilson_confidence(successes: int, total: int) -> tuple[float, float]:
    """Returns Beta-smoothed mean success rate and sample confidence in [0, 1]."""
    # Laplace/Beta(1, 1) smoothing avoids overreacting to 1-2 samples.
    est = (successes + 1.0) / (total + 2.0)
    conf = min(1.0, total / 25.0)
    return est, conf


class MemoryDB:
    """Thread-safe atomic SQLite persistent memory backing all 4 AI memory layers."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def integrity_check(self) -> bool:
        with self._lock:
            row = self._conn.execute("PRAGMA integrity_check;").fetchone()
            return row is not None and str(row[0]).lower() == "ok"

    def checkpoint(self) -> None:
        with self._lock:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
                self._conn.commit()
            except sqlite3.Error:
                pass

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.commit()
                self._conn.close()
            except sqlite3.Error:
                pass

    # ------------------------------------------------------------------
    # Layer 2: Episode Memory (`games`, `decisions`, `observations`)
    # ------------------------------------------------------------------
    def start_game(
        self,
        source: str,
        draw_mode: int,
        model_version: str,
        initial_state_hash: str,
        scoring_mode: str = "standard",
        game_id: str | None = None,
    ) -> str:
        gid = game_id or f"{source[:3]}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO games (
                    game_id, source, started_at, draw_mode, scoring_mode,
                    game_status, model_version, initial_state_hash
                ) VALUES (?, ?, ?, ?, ?, 'IN_PROGRESS', ?, ?)
                """,
                (gid, source, time.time(), int(draw_mode), scoring_mode, model_version, initial_state_hash),
            )
            self._conn.commit()
        return gid

    def record_decision(
        self,
        game_id: str,
        decision_number: int,
        state_hash: str,
        state_features: list[float],
        legal_moves: int,
        ranked_candidates: list[dict[str, Any]],
        selected_action: str,
        action_value: float,
        estimated_win_probability: float,
        search_depth: int,
        nodes_explored: int,
        decision_latency_ms: float,
        actual_result: str | None = None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT OR REPLACE INTO decisions (
                    game_id, decision_number, state_hash, state_features, legal_moves,
                    ranked_candidates, selected_action, action_value, estimated_win_probability,
                    search_depth, nodes_explored, decision_latency_ms, actual_result
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    game_id,
                    int(decision_number),
                    state_hash,
                    json.dumps([round(float(x), 4) for x in state_features]),
                    int(legal_moves),
                    json.dumps(ranked_candidates[:5]),
                    selected_action,
                    float(action_value),
                    float(estimated_win_probability),
                    int(search_depth),
                    int(nodes_explored),
                    float(decision_latency_ms),
                    actual_result,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def record_observations(
        self,
        game_id: str,
        decision_id: int | None,
        items: list[tuple[str, str, float, str, str | None]],
    ) -> None:
        if not items:
            return
        now = time.time()
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO observations (
                    game_id, decision_id, card_identity, card_position,
                    recognition_confidence, verification_status, image_reference, observation_timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [(game_id, decision_id, cid, pos, float(conf), st, ref, now) for cid, pos, conf, st, ref in items],
            )
            self._conn.commit()

    def finish_game(
        self,
        game_id: str,
        source: str,
        game_status: str,
        outcome: int,
        total_moves: int,
        foundation_final: int,
        hidden_revealed: int,
        final_state_hash: str,
        termination_reason: str,
        model_version: str,
        execution_errors: int = 0,
        score: int | None = None,
        experiences: list[dict[str, Any]] | None = None,
        patterns: list[tuple[str, str]] | None = None,
        gamma: float = 0.96,
    ) -> None:
        """Atomically commits game result, discounted experience tuples, and strategic patterns."""
        won = 1 if outcome == 1 else 0
        now = time.time()
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE games SET
                        finished_at = ?, game_status = ?, outcome = ?, total_moves = ?,
                        score = ?, hidden_revealed = ?, foundation_final = ?,
                        execution_errors = ?, final_state_hash = ?, termination_reason = ?
                    WHERE game_id = ?
                    """,
                    (
                        now,
                        game_status,
                        won,
                        int(total_moves),
                        score,
                        int(hidden_revealed),
                        int(foundation_final),
                        int(execution_errors),
                        final_state_hash,
                        termination_reason,
                        game_id,
                    ),
                )

                if experiences:
                    # Compute Monte Carlo returns combining primary win/loss (+1 / 0) with
                    # bounded potential-based shaping (never dominates true win/loss signal!).
                    n = len(experiences)
                    returns = [0.0] * n
                    running = float(won)
                    for i in range(n - 1, -1, -1):
                        shaping = float(experiences[i].get("shaping_reward", 0.0))
                        running = max(0.0, min(1.0, shaping + gamma * running))
                        returns[i] = running
                    # Anchor returns sharply toward final outcome so losses never look like wins
                    progress_frac = foundation_final / 52.0
                    rows = []
                    for i, exp in enumerate(experiences):
                        est_ret = 0.70 * float(won) + 0.20 * returns[i] + 0.10 * progress_frac
                        # Prioritize wins, high-progress episodes, and rare strategic conflicts
                        prio = 1.0 + (2.0 if won else 0.0) + float(exp.get("priority_boost", 0.0)) + 0.6 * progress_frac
                        rows.append(
                            (
                                game_id,
                                source,
                                json.dumps([round(float(x), 4) for x in exp["state_features"]]),
                                json.dumps([[round(float(x), 4) for x in af] for af in exp["candidate_action_features"]]),
                                int(exp["selected_action"]),
                                float(won),
                                round(float(est_ret), 5),
                                json.dumps(exp.get("visit_stats", [])),
                                model_version,
                                round(float(prio), 4),
                                now,
                            )
                        )
                    self._conn.executemany(
                        """
                        INSERT INTO experience (
                            game_id, source, state_features, candidate_action_features,
                            selected_action, final_reward, estimated_return,
                            search_visit_statistics, model_version, priority, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        rows,
                    )

                if patterns:
                    unique_pairs = set(patterns)
                    for sig, action_type in unique_pairs:
                        row = self._conn.execute(
                            """
                            SELECT occurrence_count, success_count, failure_count, supporting_games
                            FROM strategic_patterns WHERE pattern_signature = ? AND action_type = ?
                            """,
                            (sig, action_type),
                        ).fetchone()
                        if row is None:
                            occ = 1
                            succ = 1 if won else 0
                            fail = 0 if won else 1
                            games_list = [game_id]
                            est, conf = _wilson_confidence(succ, occ)
                            self._conn.execute(
                                """
                                INSERT INTO strategic_patterns (
                                    pattern_signature, action_type, occurrence_count, success_count,
                                    failure_count, estimated_value, confidence, supporting_games, last_updated
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (sig, action_type, occ, succ, fail, est, conf, json.dumps(games_list), now),
                            )
                        else:
                            occ = int(row["occurrence_count"]) + 1
                            succ = int(row["success_count"]) + (1 if won else 0)
                            fail = int(row["failure_count"]) + (0 if won else 1)
                            try:
                                games_list = json.loads(row["supporting_games"])
                            except Exception:
                                games_list = []
                            if game_id not in games_list:
                                games_list.append(game_id)
                                if len(games_list) > 30:
                                    games_list = games_list[-30:]
                            est, conf = _wilson_confidence(succ, occ)
                            self._conn.execute(
                                """
                                UPDATE strategic_patterns SET
                                    occurrence_count = ?, success_count = ?, failure_count = ?,
                                    estimated_value = ?, confidence = ?, supporting_games = ?, last_updated = ?
                                WHERE pattern_signature = ? AND action_type = ?
                                """,
                                (occ, succ, fail, est, conf, json.dumps(games_list), now, sig, action_type),
                            )
            self._conn.execute("PRAGMA wal_checkpoint(PASSIVE);")

    # ------------------------------------------------------------------
    # Layer 3: Strategic Pattern Lookup
    # ------------------------------------------------------------------
    def get_pattern_prior(self, pattern_signature: str, action_type: str) -> tuple[float, float, int]:
        """Returns (estimated_success_rate, confidence, occurrences) for a pattern."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT estimated_value, confidence, occurrence_count
                FROM strategic_patterns WHERE pattern_signature = ? AND action_type = ?
                """,
                (pattern_signature, action_type),
            ).fetchone()
            if row is None:
                return 0.5, 0.0, 0
            return float(row["estimated_value"]), float(row["confidence"]), int(row["occurrence_count"])

    def get_patterns_bulk(self, signatures: list[str]) -> dict[tuple[str, str], tuple[float, float]]:
        """Fast batch lookup returning {(sig, action_type): (estimated_value, confidence)}."""
        if not signatures:
            return {}
        uniq = list(set(signatures))
        placeholders = ",".join("?" for _ in uniq)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT pattern_signature, action_type, estimated_value, confidence
                FROM strategic_patterns WHERE pattern_signature IN ({placeholders})
                """,
                uniq,
            ).fetchall()
            return {
                (str(r["pattern_signature"]), str(r["action_type"])): (
                    float(r["estimated_value"]),
                    float(r["confidence"]),
                )
                for r in rows
            }

    def fetch_experiences(
        self,
        limit: int = 4000,
        source: str | None = None,
    ) -> list[dict[str, Any]]:
        """Loads training experiences ordered by priority and recency."""
        with self._lock:
            if source in ("real_gui", "simulation"):
                rows = self._conn.execute(
                    """
                    SELECT experience_id, game_id, source, state_features, candidate_action_features,
                           selected_action, final_reward, estimated_return, search_visit_statistics,
                           model_version, priority
                    FROM experience WHERE source = ?
                    ORDER BY priority DESC, experience_id DESC LIMIT ?
                    """,
                    (source, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT experience_id, game_id, source, state_features, candidate_action_features,
                           selected_action, final_reward, estimated_return, search_visit_statistics,
                           model_version, priority
                    FROM experience
                    ORDER BY priority DESC, experience_id DESC LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                out.append(
                    {
                        "experience_id": int(r["experience_id"]),
                        "game_id": str(r["game_id"]),
                        "source": str(r["source"]),
                        "state_features": json.loads(r["state_features"]),
                        "candidate_action_features": json.loads(r["candidate_action_features"]),
                        "selected_action": int(r["selected_action"]),
                        "final_reward": float(r["final_reward"]),
                        "estimated_return": float(r["estimated_return"]),
                        "visit_stats": json.loads(r["search_visit_statistics"]),
                        "model_version": str(r["model_version"]),
                        "priority": float(r["priority"]),
                    }
                )
            return out

    # ------------------------------------------------------------------
    # Layer 4: Model Registry (`model_versions`)
    # ------------------------------------------------------------------
    def register_model(
        self,
        version: str,
        training_games: int,
        win_rate: float,
        validation_score: float,
        model_path: str,
        promotion_status: str,
        notes: str = "",
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO model_versions (
                    version, training_games, training_timestamp, win_rate,
                    validation_score, model_path, promotion_status, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version,
                    int(training_games),
                    time.time(),
                    float(win_rate),
                    float(validation_score),
                    str(model_path),
                    promotion_status,
                    notes,
                ),
            )
            self._conn.commit()

    def promote_model(self, version: str, win_rate: float, validation_score: float, notes: str = "") -> None:
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "UPDATE model_versions SET promotion_status = 'archived' WHERE promotion_status = 'active'"
                )
                self._conn.execute(
                    """
                    UPDATE model_versions SET promotion_status = 'active',
                        win_rate = ?, validation_score = ?, notes = ?
                    WHERE version = ?
                    """,
                    (float(win_rate), float(validation_score), notes, version),
                )

    def get_active_model(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM model_versions WHERE promotion_status = 'active' ORDER BY model_id DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row is not None else None

    def list_models(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM model_versions ORDER BY model_id DESC").fetchall()
            return [dict(r) for r in rows]

    def rollback_to_previous_model(self) -> dict[str, Any] | None:
        """Rolls back active model to the most recently archived checkpoint."""
        with self._lock:
            with self._conn:
                prev = self._conn.execute(
                    "SELECT * FROM model_versions WHERE promotion_status = 'archived' ORDER BY model_id DESC LIMIT 1"
                ).fetchone()
                if prev is None:
                    return None
                self._conn.execute(
                    "UPDATE model_versions SET promotion_status = 'rolled_back' WHERE promotion_status = 'active'"
                )
                self._conn.execute(
                    "UPDATE model_versions SET promotion_status = 'active' WHERE model_id = ?",
                    (prev["model_id"],),
                )
                return dict(prev)

    # ------------------------------------------------------------------
    # Dashboard & Reporting Queries
    # ------------------------------------------------------------------
    def stats_summary(self) -> dict[str, Any]:
        with self._lock:
            g_total = self._conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
            g_wins = self._conn.execute("SELECT COUNT(*) FROM games WHERE outcome = 1").fetchone()[0]
            g_losses = self._conn.execute("SELECT COUNT(*) FROM games WHERE outcome = 0").fetchone()[0]
            g_real = self._conn.execute("SELECT COUNT(*) FROM games WHERE source = 'real_gui'").fetchone()[0]
            g_sim = self._conn.execute("SELECT COUNT(*) FROM games WHERE source = 'simulation'").fetchone()[0]
            d_total = self._conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
            e_total = self._conn.execute("SELECT COUNT(*) FROM experience").fetchone()[0]
            p_total = self._conn.execute("SELECT COUNT(*) FROM strategic_patterns").fetchone()[0]
            m_total = self._conn.execute("SELECT COUNT(*) FROM model_versions").fetchone()[0]
            active = self.get_active_model()
            return {
                "games_recorded": int(g_total),
                "wins": int(g_wins),
                "losses": int(g_losses),
                "real_gui_games": int(g_real),
                "sim_games": int(g_sim),
                "total_decisions": int(d_total),
                "experience_size": int(e_total),
                "patterns_learned": int(p_total),
                "models_evaluated": int(m_total),
                "active_model_version": active["version"] if active else "v0_heuristic",
                "active_model_win_rate": float(active["win_rate"]) if active else 0.0,
            }

    def list_games(self, source: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            if source in ("real_gui", "simulation"):
                rows = self._conn.execute(
                    "SELECT * FROM games WHERE source = ? ORDER BY started_at DESC LIMIT ?",
                    (source, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM games ORDER BY started_at DESC LIMIT ?", (int(limit),)
                ).fetchall()
            return [dict(r) for r in rows]
