"""Belief-state representation and observation-consistent hidden-card sampling.

Guarantees no card duplication and prevents clairvoyance leakage:
- All unseen cards come strictly from `ALL_CARDS_MASK ^ known_mask`.
- Sampling without replacement assigns consistent hidden identities for a single
  simulation rollout only — never written back into the authoritative root state.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from engine.fast_state import (
    ALL_CARDS_MASK,
    CARD_BIT,
    CARD_RANK,
    CARD_SUIT,
    FACE_DOWN_OFFSET,
    UNKNOWN_DOWN,
    UNKNOWN_UP,
    FastState,
    compute_zhash,
)


@dataclass(slots=True)
class BeliefState:
    """Tracks the observable card-knowledge distribution for a FastState."""

    known_mask: int
    unseen_ids: tuple[int, ...]

    @classmethod
    def from_fast_state(cls, state: FastState) -> "BeliefState":
        unknown_mask = ALL_CARDS_MASK ^ state.known_mask
        unseen = tuple(cid for cid in range(52) if (unknown_mask & CARD_BIT[cid]))
        return cls(known_mask=state.known_mask, unseen_ids=unseen)

    @property
    def unseen_count(self) -> int:
        return len(self.unseen_ids)

    def probability_of(self, card_id: int) -> float:
        """Uniform probability that a single unknown position holds `card_id`."""
        if not self.unseen_ids or (self.known_mask & CARD_BIT[card_id]):
            return 0.0
        return 1.0 / float(len(self.unseen_ids))

    def unseen_by_suit(self) -> dict[int, int]:
        counts = {0: 0, 1: 0, 2: 0, 3: 0}
        for cid in self.unseen_ids:
            counts[CARD_SUIT[cid]] += 1
        return counts

    def unseen_rank_count(self, rank: int) -> int:
        return sum(1 for cid in self.unseen_ids if CARD_RANK[cid] == rank)

    def reveal(self, card_id: int) -> "BeliefState":
        """Returns updated BeliefState after observing `card_id`."""
        bit = CARD_BIT[card_id]
        if self.known_mask & bit:
            return self
        return BeliefState(
            known_mask=self.known_mask | bit,
            unseen_ids=tuple(cid for cid in self.unseen_ids if cid != card_id),
        )

    def sample_determinization(self, state: FastState, rng: random.Random) -> FastState:
        """Samples one internally consistent full-deck assignment without replacement.

        ONLY for internal simulation rollouts — never replaces the authoritative
        observable root state, preventing clairvoyance leakage.
        """
        if not state.has_unknown_cards:
            return state

        pool = list(self.unseen_ids)
        rng.shuffle(pool)
        idx = 0

        def next_card(face_up: bool) -> int:
            nonlocal idx
            if idx >= len(pool):
                return UNKNOWN_UP if face_up else UNKNOWN_DOWN
            cid = pool[idx]
            idx += 1
            return cid if face_up else (cid + FACE_DOWN_OFFSET)

        stock = tuple(
            next_card(False) if c >= UNKNOWN_UP else c
            for c in state.stock
        )
        waste = tuple(
            next_card(True) if c >= UNKNOWN_UP else c
            for c in state.waste
        )
        tableau = tuple(
            tuple(
                next_card(c == UNKNOWN_UP) if c >= UNKNOWN_UP else c
                for c in col
            )
            for col in state.tableau
        )
        zh = compute_zhash(stock, waste, tableau, state.foundations, state.draw_mode, 0)
        return FastState(
            stock=stock,
            waste=waste,
            tableau=tableau,
            foundations=state.foundations,
            draw_mode=state.draw_mode,
            stock_passes=state.stock_passes,
            known_mask=state.known_mask | (ALL_CARDS_MASK if idx >= len(pool) else 0),
            zhash=zh,
        )
