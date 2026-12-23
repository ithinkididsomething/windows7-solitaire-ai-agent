"""Training, observation-consistent simulation, evaluation gate, and GUI trainer."""

from training.evaluator import EvalReport, compare_and_maybe_promote, evaluate_policy_on_deals
from training.simulator import EpisodeSummary, SimulatedKlondikeEnv, run_incremental_training

__all__ = [
    "EpisodeSummary",
    "EvalReport",
    "SimulatedKlondikeEnv",
    "compare_and_maybe_promote",
    "evaluate_policy_on_deals",
    "run_incremental_training",
]
