"""Pure-NumPy Value & Policy models, balanced replay buffer, and versioned trainer.

Zero heavy dependencies (uses existing NumPy only). Sub-millisecond inference keeps
the real-time decision engine well inside its 100ms budget.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config.settings import BASE_DIR
from learning.features import ACTION_FEATURE_DIM, STATE_FEATURE_DIM

DEFAULT_MODELS_DIR = BASE_DIR / "models"


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x_c = np.clip(x, -18.0, 18.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    exps = np.exp(np.clip(shifted, -20.0, 20.0))
    s = float(np.sum(exps))
    if s <= 1e-12:
        return np.full_like(logits, 1.0 / max(1, logits.size), dtype=np.float32)
    return (exps / s).astype(np.float32)


class ValueModel:
    """2-layer tanh-MLP predicting V(s) = P(victory | observable state features)."""

    def __init__(self, in_dim: int = STATE_FEATURE_DIM, hidden_dim: int = 24, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.w1 = (rng.standard_normal((in_dim, hidden_dim)) * np.sqrt(1.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = (rng.standard_normal((hidden_dim, 1)) * np.sqrt(1.0 / hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(1, dtype=np.float32)

    def predict(self, x: np.ndarray) -> float:
        h = np.tanh(x @ self.w1 + self.b1)
        out = float(_sigmoid(float((h @ self.w2 + self.b2)[0])))
        return max(0.0, min(1.0, out))

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        h = np.tanh(X @ self.w1 + self.b1)
        return _sigmoid((h @ self.w2 + self.b2).ravel()).astype(np.float32)

    def clone(self) -> "ValueModel":
        m = ValueModel(self.in_dim, self.hidden_dim)
        m.w1 = self.w1.copy()
        m.b1 = self.b1.copy()
        m.w2 = self.w2.copy()
        m.b2 = self.b2.copy()
        return m

    def train_batch(self, X: np.ndarray, y: np.ndarray, lr: float = 0.018, l2: float = 1e-3) -> float:
        """One vectorized Adam-free SGD step with L2 decay minimizing BCE loss."""
        n = max(1, X.shape[0])
        h = np.tanh(X @ self.w1 + self.b1)
        logits = (h @ self.w2 + self.b2).ravel()
        pred = _sigmoid(logits)
        eps = 1e-6
        loss = float(-np.mean(y * np.log(pred + eps) + (1.0 - y) * np.log(1.0 - pred + eps)))

        dz = ((pred - y) / n).reshape(-1, 1)  # (N, 1)
        dw2 = h.T @ dz + l2 * self.w2
        db2 = np.sum(dz, axis=0)
        dh = (dz @ self.w2.T) * (1.0 - h * h)
        dw1 = X.T @ dh + l2 * self.w1
        db1 = np.sum(dh, axis=0)

        self.w2 -= (lr * np.clip(dw2, -2.0, 2.0)).astype(np.float32)
        self.b2 -= (lr * np.clip(db2, -2.0, 2.0)).astype(np.float32)
        self.w1 -= (lr * np.clip(dw1, -2.0, 2.0)).astype(np.float32)
        self.b1 -= (lr * np.clip(db1, -2.0, 2.0)).astype(np.float32)
        return loss


class PolicyModel:
    """2-layer preference network outputting softmax action priors P(a | s)."""

    def __init__(
        self,
        state_dim: int = STATE_FEATURE_DIM,
        action_dim: int = ACTION_FEATURE_DIM,
        hidden_dim: int = 18,
        seed: int = 13,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.state_dim = state_dim
        self.action_dim = action_dim
        in_dim = state_dim + action_dim
        self.hidden_dim = hidden_dim
        self.w1 = (rng.standard_normal((in_dim, hidden_dim)) * np.sqrt(1.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = (rng.standard_normal((hidden_dim, 1)) * np.sqrt(1.0 / hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(1, dtype=np.float32)

    def score_actions(self, state_feat: np.ndarray, action_feats: np.ndarray) -> np.ndarray:
        """Returns probability distribution over K candidate actions."""
        k = action_feats.shape[0]
        if k == 0:
            return np.empty(0, dtype=np.float32)
        s_rep = np.broadcast_to(state_feat.reshape(1, -1), (k, self.state_dim))
        inp = np.concatenate([s_rep, action_feats], axis=1)
        h = np.tanh(inp @ self.w1 + self.b1)
        logits = (h @ self.w2 + self.b2).ravel()
        return _softmax(logits)

    def clone(self) -> "PolicyModel":
        m = PolicyModel(self.state_dim, self.action_dim, self.hidden_dim)
        m.w1 = self.w1.copy()
        m.b1 = self.b1.copy()
        m.w2 = self.w2.copy()
        m.b2 = self.b2.copy()
        return m

    def train_sample(
        self,
        state_feat: np.ndarray,
        action_feats: np.ndarray,
        target_dist: np.ndarray,
        weight: float = 1.0,
        lr: float = 0.012,
        l2: float = 5e-4,
    ) -> float:
        """Cross-entropy update guiding policy priors toward MCTS visits & winning outcomes."""
        k = action_feats.shape[0]
        if k < 2:
            return 0.0
        s_rep = np.broadcast_to(state_feat.reshape(1, -1), (k, self.state_dim))
        inp = np.concatenate([s_rep, action_feats], axis=1)
        h = np.tanh(inp @ self.w1 + self.b1)
        logits = (h @ self.w2 + self.b2).ravel()
        probs = _softmax(logits)
        eps = 1e-6
        loss = float(-np.sum(target_dist * np.log(probs + eps)) * weight)

        dz = ((probs - target_dist) * weight).reshape(-1, 1)
        dw2 = h.T @ dz + l2 * self.w2
        db2 = np.sum(dz, axis=0)
        dh = (dz @ self.w2.T) * (1.0 - h * h)
        dw1 = inp.T @ dh + l2 * self.w1
        db1 = np.sum(dh, axis=0)

        self.w2 -= (lr * np.clip(dw2, -2.0, 2.0)).astype(np.float32)
        self.b2 -= (lr * np.clip(db2, -2.0, 2.0)).astype(np.float32)
        self.w1 -= (lr * np.clip(dw1, -2.0, 2.0)).astype(np.float32)
        self.b1 -= (lr * np.clip(db1, -2.0, 2.0)).astype(np.float32)
        return loss


@dataclass
class ModelBundle:
    """Versioned pair of learned Value + Policy models with metadata."""

    version: str
    value_model: ValueModel
    policy_model: PolicyModel
    training_games: int = 0
    val_loss_value: float = 0.0
    val_loss_policy: float = 0.0
    weight_blend: float = 0.35  # smooth blend weight against multistage heuristic

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        npz_path = directory / "weights.npz"
        tmp_path = directory / "weights.tmp.npz"
        np.savez(
            tmp_path,
            v_w1=self.value_model.w1,
            v_b1=self.value_model.b1,
            v_w2=self.value_model.w2,
            v_b2=self.value_model.b2,
            p_w1=self.policy_model.w1,
            p_b1=self.policy_model.b1,
            p_w2=self.policy_model.w2,
            p_b2=self.policy_model.b2,
        )
        tmp_path.replace(npz_path)
        meta_path = directory / "metadata.json"
        meta = {
            "version": self.version,
            "training_games": self.training_games,
            "val_loss_value": round(self.val_loss_value, 5),
            "val_loss_policy": round(self.val_loss_policy, 5),
            "weight_blend": self.weight_blend,
            "saved_at": time.time(),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return directory

    @classmethod
    def load(cls, directory: Path) -> "ModelBundle":
        data = np.load(directory / "weights.npz")
        meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        vm = ValueModel(in_dim=int(data["v_w1"].shape[0]), hidden_dim=int(data["v_w1"].shape[1]))
        vm.w1, vm.b1, vm.w2, vm.b2 = data["v_w1"], data["v_b1"], data["v_w2"], data["v_b2"]
        pm = PolicyModel(hidden_dim=int(data["p_w1"].shape[1]))
        pm.w1, pm.b1, pm.w2, pm.b2 = data["p_w1"], data["p_b1"], data["p_w2"], data["p_b2"]
        return cls(
            version=str(meta["version"]),
            value_model=vm,
            policy_model=pm,
            training_games=int(meta.get("training_games", 0)),
            val_loss_value=float(meta.get("val_loss_value", 0.0)),
            val_loss_policy=float(meta.get("val_loss_policy", 0.0)),
            weight_blend=float(meta.get("weight_blend", 0.35)),
        )


class ExperienceReplayBuffer:
    """Balanced, deduplicated replay buffer mixing wins, losses, and informative states."""

    def __init__(self, experiences: list[dict[str, Any]]) -> None:
        seen_sigs: set[tuple[int, ...]] = set()
        self.wins: list[dict[str, Any]] = []
        self.losses: list[dict[str, Any]] = []
        for exp in experiences:
            # Deduplicate near-identical feature snapshots quantized to 0.05 buckets
            sig = tuple(int(round(float(v) * 20.0)) for v in exp["state_features"][:12]) + (int(exp["selected_action"]),)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            if float(exp["final_reward"]) >= 0.5:
                self.wins.append(exp)
            else:
                self.losses.append(exp)

    def __len__(self) -> int:
        return len(self.wins) + len(self.losses)

    def sample_balanced(self, max_samples: int, seed: int = 0) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        if not self.wins and not self.losses:
            return []
        if not self.wins or not self.losses:
            pool = list(self.wins or self.losses)
            rng.shuffle(pool)
            return pool[:max_samples]
        # Keep up to 50/50 balance (or proportional capped at 2:1) so neither class dominates
        half = max_samples // 2
        w_pool = sorted(self.wins, key=lambda e: e["priority"], reverse=True)
        l_pool = sorted(self.losses, key=lambda e: e["priority"], reverse=True)
        rng.shuffle(w_pool[: min(len(w_pool), half * 2)])
        rng.shuffle(l_pool[: min(len(l_pool), half * 2)])
        take_w = min(len(w_pool), half)
        take_l = min(len(l_pool), max_samples - take_w)
        out = w_pool[:take_w] + l_pool[:take_l]
        rng.shuffle(out)
        return out


class ModelTrainer:
    """Trains candidate Value + Policy models incrementally from SQLite experience."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def train_candidate(
        self,
        experiences: list[dict[str, Any]],
        version: str,
        training_games: int,
        base_bundle: ModelBundle | None = None,
        epochs: int = 10,
        seed: int = 42,
    ) -> tuple[ModelBundle, Path]:
        buf = ExperienceReplayBuffer(experiences)
        samples = buf.sample_balanced(max_samples=1200, seed=seed)
        if base_bundle is not None:
            vm = base_bundle.value_model.clone()
            pm = base_bundle.policy_model.clone()
        else:
            vm = ValueModel(seed=seed)
            pm = PolicyModel(seed=seed + 1)

        if len(samples) < 8:
            bundle = ModelBundle(version=version, value_model=vm, policy_model=pm, training_games=training_games)
            path = bundle.save(self.models_dir / version)
            return bundle, path

        rng = random.Random(seed)
        rng.shuffle(samples)
        split = max(1, int(len(samples) * 0.85))
        train_set = samples[:split]
        val_set = samples[split:] or train_set[-max(1, len(train_set) // 5) :]

        X_tr = np.array([e["state_features"] for e in train_set], dtype=np.float32)
        y_tr = np.array([e["estimated_return"] for e in train_set], dtype=np.float32)
        X_va = np.array([e["state_features"] for e in val_set], dtype=np.float32)
        y_va = np.array([e["estimated_return"] for e in val_set], dtype=np.float32)

        for ep in range(epochs):
            lr_v = 0.14 * (0.94 ** ep)
            lr_p = 0.016 * (0.94 ** ep)
            perm = np.random.default_rng(seed + ep).permutation(X_tr.shape[0])
            for start in range(0, X_tr.shape[0], 16):
                idx = perm[start : start + 16]
                vm.train_batch(X_tr[idx], y_tr[idx], lr=lr_v, l2=5e-4)

            for e in train_set:
                c_feats = np.array(e["candidate_action_features"], dtype=np.float32)
                if c_feats.ndim != 2 or c_feats.shape[0] < 2:
                    continue
                k = c_feats.shape[0]
                vstats = e.get("visit_stats") or []
                if len(vstats) == k and sum(vstats) > 0:
                    target = np.array(vstats, dtype=np.float32)
                    target = target / float(np.sum(target))
                else:
                    target = np.zeros(k, dtype=np.float32)
                    sel = max(0, min(k - 1, int(e["selected_action"])))
                    target[sel] = 1.0
                # Advantage-style weighting: emphasize decisions from winning / high-progress runs
                w = 1.3 if float(e["final_reward"]) >= 0.5 else 0.75
                sf = np.array(e["state_features"], dtype=np.float32)
                pm.train_sample(sf, c_feats, target, weight=w, lr=lr_p, l2=5e-4)

        preds = vm.predict_batch(X_va)
        eps = 1e-6
        val_loss_v = float(-np.mean(y_va * np.log(preds + eps) + (1.0 - y_va) * np.log(1.0 - preds + eps)))

        p_losses: list[float] = []
        for e in val_set:
            c_feats = np.array(e["candidate_action_features"], dtype=np.float32)
            if c_feats.ndim != 2 or c_feats.shape[0] < 2:
                continue
            probs = pm.score_actions(np.array(e["state_features"], dtype=np.float32), c_feats)
            sel = max(0, min(c_feats.shape[0] - 1, int(e["selected_action"])))
            p_losses.append(float(-np.log(probs[sel] + eps)))
        val_loss_p = float(np.mean(p_losses)) if p_losses else 0.0

        # Increase model influence gently as training experience grows, capped at 0.55
        blend = min(0.55, 0.15 + (training_games / 200.0) * 0.40)
        bundle = ModelBundle(
            version=version,
            value_model=vm,
            policy_model=pm,
            training_games=training_games,
            val_loss_value=val_loss_v,
            val_loss_policy=val_loss_p,
            weight_blend=blend,
        )
        out_dir = bundle.save(self.models_dir / version)
        return bundle, out_dir
