"""Move verification comparing EXPECTED state against OBSERVED screen state."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from engine.game_state import GameState
from perception.screen_capture import images_diff_ratio


@dataclass
class VerificationResult:
    verified: bool
    screen_changed: bool
    diff_ratio: float
    mismatches: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.verified:
            return f"VERIFIED (diff={self.diff_ratio:.4f})"
        return f"MISMATCH (diff={self.diff_ratio:.4f}): " + "; ".join(self.mismatches)


def verify_move(
    expected: GameState,
    observed: GameState,
    before_img: np.ndarray | None = None,
    after_img: np.ndarray | None = None,
    min_diff_ratio: float = 0.002,
) -> VerificationResult:
    """Compares expected post-move state against freshly reconstructed observed state."""
    mismatches: list[str] = []
    diff_ratio = 1.0
    screen_changed = True

    if before_img is not None and after_img is not None:
        diff_ratio = images_diff_ratio(before_img, after_img)
        screen_changed = diff_ratio >= min_diff_ratio
        if not screen_changed:
            mismatches.append("Screen image did not change after action.")

    # Check foundation progression
    if observed.foundation_count != expected.foundation_count:
        mismatches.append(
            f"Foundation count mismatch: expected {expected.foundation_count}, observed {observed.foundation_count}"
        )

    # Check stock / waste emptiness transitions.
    # If stock contains unknown cards, its exact remaining count isn't directly observable
    # until it visually turns empty, so only flag unexpected emptiness on non-draw moves
    # or when expected non-empty became unexpectedly empty.
    has_unknown_stock = any(c.is_unknown for c in expected.stock) or any(c.is_unknown for c in observed.stock)
    if not has_unknown_stock and (len(observed.stock) == 0) != (len(expected.stock) == 0):
        mismatches.append(
            f"Stock empty mismatch: expected empty={len(expected.stock)==0}, observed empty={len(observed.stock)==0}"
        )
    if (len(observed.waste) == 0) != (len(expected.waste) == 0):
        # In Draw-3 (or multi-card Waste), playing the top waste card reveals the card underneath,
        # so observed.waste stays non-empty even when our 1-card expected waste became empty.
        allow_waste_underneath = (
            len(expected.waste) == 0
            and len(observed.waste) > 0
            and screen_changed
            and observed.foundation_count >= expected.foundation_count
        )
        if not allow_waste_underneath:
            mismatches.append(
                f"Waste empty mismatch: expected empty={len(expected.waste)==0}, observed empty={len(observed.waste)==0}"
            )

    # Check tableau column lengths and top known cards
    for i in range(7):
        exp_col = expected.tableau[i]
        obs_col = observed.tableau[i]
        if len(exp_col) != len(obs_col):
            mismatches.append(
                f"Tableau {i+1} height mismatch: expected {len(exp_col)}, observed {len(obs_col)}"
            )
            continue
        if exp_col and obs_col:
            et, ot = exp_col[-1], obs_col[-1]
            if not et.is_unknown and not ot.is_unknown and et.card_id != ot.card_id:
                mismatches.append(
                    f"Tableau {i+1} top card mismatch: expected {et}, observed {ot}"
                )
            if et.face_up != ot.face_up:
                mismatches.append(
                    f"Tableau {i+1} top visibility mismatch: expected face_up={et.face_up}, observed {ot.face_up}"
                )

    return VerificationResult(
        verified=len(mismatches) == 0,
        screen_changed=screen_changed,
        diff_ratio=diff_ratio,
        mismatches=mismatches,
    )
