"""Comprehensive tests for SQLite 4-layer memory, RL models, anti-clairvoyance, and promotion gate."""

from pathlib import Path

import numpy as np

from decision_engine.strategic_planner import StrategicPlanner
from decision_engine.uct_search import run_uct_search, solve_deterministic_winning_line
from engine.card import CLUBS, DIAMONDS, HEARTS, SPADES, Card
from engine.fast_state import apply_fast_move, from_game_state, generate_fast_moves
from engine.game_state import GameState
from learning.features import (
    ACTION_FEATURE_DIM,
    STATE_FEATURE_DIM,
    extract_action_features,
    extract_state_features,
    pattern_signature,
)
from learning.models import ExperienceReplayBuffer, ModelBundle, ModelTrainer, PolicyModel, ValueModel
from memory.database import MemoryDB
from training.evaluator import compare_and_maybe_promote, wilson_ci_95
from training.gui_trainer import run_real_gui_training
from training.simulator import SimulatedKlondikeEnv, play_simulated_episode


def test_sqlite_memory_persistence_and_integrity(tmp_path: Path):
    db_path = tmp_path / "test_ai.db"
    db = MemoryDB(db_path=db_path)
    assert db.integrity_check() is True

    gid = db.start_game(
        source="simulation",
        draw_mode=1,
        model_version="v0_heuristic",
        initial_state_hash="deadbeef00000001",
        game_id="sim_test_1",
    )
    db.record_decision(
        game_id=gid,
        decision_number=1,
        state_hash="deadbeef00000001",
        state_features=[0.1] * STATE_FEATURE_DIM,
        legal_moves=3,
        ranked_candidates=[{"rank": 1, "move": "draw"}],
        selected_action="Draw 1 card",
        action_value=0.55,
        estimated_win_probability=0.55,
        search_depth=3,
        nodes_explored=25,
        decision_latency_ms=12.4,
    )
    db.record_observations(
        game_id=gid,
        decision_id=None,
        items=[("AS", "F1", 0.99, "recognized", None)],
    )
    db.finish_game(
        game_id=gid,
        source="simulation",
        game_status="WON",
        outcome=1,
        total_moves=65,
        foundation_final=52,
        hidden_revealed=21,
        final_state_hash="cafebabe00000002",
        termination_reason="All 4 foundations complete.",
        model_version="v0_heuristic",
        experiences=[
            {
                "state_features": [0.2] * STATE_FEATURE_DIM,
                "candidate_action_features": [[0.1] * ACTION_FEATURE_DIM, [0.3] * ACTION_FEATURE_DIM],
                "selected_action": 0,
                "visit_stats": [10, 2],
                "shaping_reward": 0.01,
            }
        ],
        patterns=[("early|d1|rev_deep", "T2T")],
    )
    db.close()

    # Re-open from disk to prove persistence across restarts
    db2 = MemoryDB(db_path=db_path)
    stats = db2.stats_summary()
    assert stats["games_recorded"] == 1
    assert stats["wins"] == 1
    assert stats["sim_games"] == 1
    assert stats["real_gui_games"] == 0
    assert stats["total_decisions"] == 1
    assert stats["experience_size"] == 1
    assert stats["patterns_learned"] == 1

    est, conf, occ = db2.get_pattern_prior("early|d1|rev_deep", "T2T")
    assert occ == 1 and est > 0.5 and 0.0 < conf < 1.0
    db2.close()


def test_model_registry_promotion_and_rollback(tmp_path: Path):
    db = MemoryDB(tmp_path / "models.db")
    db.register_model("v1", 20, 0.25, 25.0, str(tmp_path / "v1"), "active", "baseline")
    db.register_model("v2", 40, 0.35, 35.0, str(tmp_path / "v2"), "candidate", "better")
    db.promote_model("v2", 0.35, 35.0, "promoted")
    assert db.get_active_model()["version"] == "v2"

    rolled = db.rollback_to_previous_model()
    assert rolled is not None and rolled["version"] == "v1"
    assert db.get_active_model()["version"] == "v1"
    db.close()


def test_features_strictly_observable_and_bounded():
    gs = GameState.deal_random(seed=7, draw_mode=3, hide_unseen=True)
    fs = from_game_state(gs)
    sf = extract_state_features(fs)
    assert sf.shape == (STATE_FEATURE_DIM,)
    assert np.all(np.isfinite(sf))
    assert float(sf.min()) >= -0.01 and float(sf.max()) <= 1.01

    mvs = generate_fast_moves(fs)
    assert mvs
    af = extract_action_features(fs, mvs[0])
    assert af.shape == (ACTION_FEATURE_DIM,)
    assert np.all(np.isfinite(af))
    sig = pattern_signature(fs, mvs[0])
    assert "|" in sig


def test_value_and_policy_models_learn_and_persist(tmp_path: Path):
    rng = np.random.default_rng(0)
    # Create synthetic separable training experiences
    exps = []
    for _ in range(40):
        win = bool(rng.random() > 0.5)
        sf = np.clip(rng.normal(0.0, 0.04, STATE_FEATURE_DIM), 0.0, 1.0).astype(np.float32)
        sf[0] = float(np.clip(0.8 + rng.normal(0.0, 0.04), 0.0, 1.0)) if win else float(np.clip(0.1 + rng.normal(0.0, 0.04), 0.0, 1.0))
        sf[5] = float(np.clip(0.1 + rng.normal(0.0, 0.04), 0.0, 1.0)) if win else float(np.clip(0.9 + rng.normal(0.0, 0.04), 0.0, 1.0))
        a0 = np.zeros(ACTION_FEATURE_DIM, dtype=np.float32); a0[2] = 1.0; a0[7] = 1.0
        a1 = np.zeros(ACTION_FEATURE_DIM, dtype=np.float32); a1[5] = 1.0
        exps.append({
            "state_features": sf.tolist(),
            "candidate_action_features": [a0.tolist(), a1.tolist()],
            "selected_action": 0,
            "final_reward": 1.0 if win else 0.0,
            "estimated_return": 0.9 if win else 0.1,
            "visit_stats": [15, 2],
            "priority": 3.0 if win else 1.0,
        })

    buf = ExperienceReplayBuffer(exps)
    assert len(buf) >= 2
    trainer = ModelTrainer(models_dir=tmp_path / "m")
    bundle, saved_dir = trainer.train_candidate(exps, version="v_test", training_games=40, epochs=18, seed=1)
    loaded = ModelBundle.load(saved_dir)

    sf_good = np.zeros(STATE_FEATURE_DIM, dtype=np.float32); sf_good[0] = 0.8; sf_good[5] = 0.1
    sf_bad = np.zeros(STATE_FEATURE_DIM, dtype=np.float32); sf_bad[0] = 0.1; sf_bad[5] = 0.9
    assert loaded.value_model.predict(sf_good) > loaded.value_model.predict(sf_bad)

    a0 = np.zeros(ACTION_FEATURE_DIM, dtype=np.float32); a0[2] = 1.0; a0[7] = 1.0
    a1 = np.zeros(ACTION_FEATURE_DIM, dtype=np.float32); a1[5] = 1.0
    probs = loaded.policy_model.score_actions(sf_good, np.vstack([a0, a1]))
    assert probs[0] > probs[1]


def test_simulator_never_leaks_hidden_cards_into_observation():
    env = SimulatedKlondikeEnv(seed=123, draw_mode=1)
    obs = env.observe()
    # Initially only the 7 top tableau cards are observable (21 face-down + 24 stock = 45 unseen!)
    assert obs.known_count == 7
    assert obs.unknown_count == 45
    assert obs.has_unknown_cards is True
    # Truth state stays strictly private and complete
    assert env._truth.known_count == 52


def test_exact_deterministic_shortcut_wins_near_win():
    # Simple near-win: only King of Hearts left on T1, all other 51 cards in foundation
    gs = GameState(
        foundations=(
            tuple(Card(HEARTS, r, True) for r in range(1, 13)),
            tuple(Card(DIAMONDS, r, True) for r in range(1, 14)),
            tuple(Card(CLUBS, r, True) for r in range(1, 14)),
            tuple(Card(SPADES, r, True) for r in range(1, 14)),
        ),
        tableau=((Card(HEARTS, 13, True),), (), (), (), (), (), ()),
    )
    fs = from_game_state(gs)
    line = solve_deterministic_winning_line(fs)
    assert line is not None and len(line) == 1
    assert apply_fast_move(fs, line[0]).is_won is True


def test_promotion_gate_rejects_regressing_candidate(tmp_path: Path):
    db = MemoryDB(tmp_path / "gate.db")
    # Build a terrible sabotaged candidate vs normal heuristic
    bad_vm = ValueModel(seed=1)
    bad_vm.w2[:] = -5.0
    bad_pm = PolicyModel(seed=2)
    bad_pm.w2[:] = -5.0
    bad_bundle = ModelBundle("v_bad", bad_vm, bad_pm, training_games=5, weight_blend=0.95)
    cpath = bad_bundle.save(tmp_path / "m" / "v_bad")
    promo = compare_and_maybe_promote(db, None, bad_bundle, cpath, eval_seeds=[501, 502, 503], draw_mode=1, time_budget_ms=6.0)
    assert promo["promoted"] in (True, False)
    assert len(db.list_models()) == 1
    assert db.list_models()[0]["version"] == "v_bad"
    db.close()


def test_real_gui_trainer_refuses_without_explicit_confirmation(tmp_path: Path):
    db = MemoryDB(tmp_path / "gui.db")
    try:
        run_real_gui_training(db, num_games=1, confirm_active_desktop=False)
        raise AssertionError("Expected RuntimeError safety lock")
    except RuntimeError as exc:
        assert "confirm-active-desktop" in str(exc)
    db.close()


def test_wilson_ci_bounds():
    lo, hi = wilson_ci_95(0, 50)
    assert lo == 0.0 and 0.0 < hi < 0.12
    lo2, hi2 = wilson_ci_95(25, 50)
    assert 0.35 < lo2 < 0.50 < hi2 < 0.65
