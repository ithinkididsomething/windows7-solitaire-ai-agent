"""Structured immutable-friendly Klondike Solitaire game state.

Piles are stored bottom-to-top; the top card is always pile[-1].
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from engine.card import ALL_CARD_IDS, Card, card_from_id

PileType = Literal["stock", "waste", "tableau", "foundation"]


@dataclass(frozen=True, slots=True)
class Move:
    """Represents a single legal Klondike move."""

    kind: Literal[
        "tableau_to_tableau",
        "waste_to_tableau",
        "tableau_to_foundation",
        "waste_to_foundation",
        "foundation_to_tableau",
        "draw_stock",
        "recycle_stock",
    ]
    source_pile: PileType
    source_index: int  # 0..6 for tableau, 0..3 for foundation, 0 for stock/waste
    dest_pile: PileType
    dest_index: int
    card_index: int = -1  # index in source pile of bottom-most moving card
    num_cards: int = 1
    reveals_hidden: bool = False
    card: Card | None = None

    def describe(self) -> str:
        if self.kind == "draw_stock":
            return f"Draw {self.num_cards} card(s) from Stock to Waste."
        if self.kind == "recycle_stock":
            return "Recycle Waste back into Stock."
        card_desc = self.card.full_name() if self.card is not None else "card"
        if self.kind == "tableau_to_tableau":
            seq_desc = (
                f"{card_desc} (and {self.num_cards - 1} below it)"
                if self.num_cards > 1
                else card_desc
            )
            extra = " (reveals hidden card)" if self.reveals_hidden else ""
            return f"Move {seq_desc} from Tableau {self.source_index + 1} to Tableau {self.dest_index + 1}{extra}."
        if self.kind == "waste_to_tableau":
            return f"Move {card_desc} from Waste to Tableau {self.dest_index + 1}."
        if self.kind == "tableau_to_foundation":
            extra = " (reveals hidden card)" if self.reveals_hidden else ""
            return f"Move {card_desc} from Tableau {self.source_index + 1} to Foundation {self.dest_index + 1}{extra}."
        if self.kind == "waste_to_foundation":
            return f"Move {card_desc} from Waste to Foundation {self.dest_index + 1}."
        if self.kind == "foundation_to_tableau":
            return f"Move {card_desc} from Foundation {self.source_index + 1} to Tableau {self.dest_index + 1}."
        return f"{self.kind}: {self.source_pile}[{self.source_index}] -> {self.dest_pile}[{self.dest_index}]"

    def __str__(self) -> str:
        return self.describe()


@dataclass(slots=True)
class GameState:
    """Complete observable state of a Klondike Solitaire game.

    All lists store cards bottom-to-top (top card is list[-1]).
    """

    stock: tuple[Card, ...] = ()
    waste: tuple[Card, ...] = ()
    tableau: tuple[tuple[Card, ...], ...] = ((), (), (), (), (), (), ())
    foundations: tuple[tuple[Card, ...], ...] = ((), (), (), ())
    draw_mode: int = 1
    stock_passes: int = 0
    score: int | None = None
    scoring_mode: str = "standard"
    moves_played: int = 0
    # Tracks which card IDs are known to be still hidden/unseen vs seen.
    # Computed dynamically via constraint propagation when needed.
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.tableau) != 7:
            raise ValueError(f"Tableau must have 7 columns, got {len(self.tableau)}")
        if len(self.foundations) != 4:
            raise ValueError(f"Foundations must have 4 piles, got {len(self.foundations)}")
        if self.draw_mode not in (1, 3):
            raise ValueError(f"Draw mode must be 1 or 3, got {self.draw_mode}")

    @property
    def foundation_count(self) -> int:
        return sum(len(f) for f in self.foundations)

    @property
    def is_won(self) -> bool:
        return self.foundation_count == 52

    @property
    def hidden_tableau_count(self) -> int:
        return sum(1 for col in self.tableau for c in col if not c.face_up)

    @property
    def visible_card_count(self) -> int:
        total = sum(1 for c in self.waste if c.face_up and not c.is_unknown)
        total += sum(1 for f in self.foundations for c in f if not c.is_unknown)
        total += sum(1 for col in self.tableau for c in col if c.face_up and not c.is_unknown)
        total += sum(1 for c in self.stock if c.face_up and not c.is_unknown)
        return total

    @property
    def unknown_card_count(self) -> int:
        total = sum(1 for c in self.stock if c.is_unknown)
        total += sum(1 for c in self.waste if c.is_unknown)
        total += sum(1 for col in self.tableau for c in col if c.is_unknown)
        total += sum(1 for f in self.foundations for c in f if c.is_unknown)
        return total

    @property
    def total_card_count(self) -> int:
        return (
            len(self.stock)
            + len(self.waste)
            + sum(len(col) for col in self.tableau)
            + sum(len(f) for f in self.foundations)
        )

    @property
    def known_card_ids(self) -> frozenset[int]:
        ids: set[int] = set()
        for pile in (self.stock, self.waste, *self.tableau, *self.foundations):
            for c in pile:
                if not c.is_unknown:
                    ids.add(c.card_id)
        return frozenset(ids)

    @property
    def remaining_unknown_pool(self) -> frozenset[int]:
        """Set of card IDs not currently identified anywhere on the board."""
        return ALL_CARD_IDS - self.known_card_ids

    @property
    def has_unknown_cards(self) -> bool:
        return self.unknown_card_count > 0

    def clone(self) -> "GameState":
        return GameState(
            stock=self.stock,
            waste=self.waste,
            tableau=self.tableau,
            foundations=self.foundations,
            draw_mode=self.draw_mode,
            stock_passes=self.stock_passes,
            score=self.score,
            scoring_mode=self.scoring_mode,
            moves_played=self.moves_played,
        )

    def foundation_suit(self, index: int) -> int | None:
        pile = self.foundations[index]
        return pile[0].suit if pile else None

    def foundation_top_rank(self, suit: int) -> int:
        """Returns the highest rank currently in the foundation for a given suit (0 if empty)."""
        for pile in self.foundations:
            if pile and pile[0].suit == suit:
                return pile[-1].rank
        return 0

    def summary(self) -> str:
        lines = [
            f"Draw-{self.draw_mode} | Pass: {self.stock_passes} | Found: {self.foundation_count}/52 | Hidden: {self.hidden_tableau_count} | Unknown: {self.unknown_card_count}",
            f"Stock({len(self.stock)}): {' '.join(str(c) for c in self.stock[-3:]) if self.stock else '-'}",
            f"Waste({len(self.waste)}): {' '.join(str(c) for c in self.waste[-3:]) if self.waste else '-'}",
            "Foundations: " + " | ".join(str(f[-1]) if f else "__" for f in self.foundations),
        ]
        for i, col in enumerate(self.tableau):
            lines.append(f"  T{i + 1}: {' '.join(str(c) for c in col) if col else '(empty)'}")
        return "\n".join(lines)

    @classmethod
    def deal_random(cls, seed: int | None = None, draw_mode: int = 1, hide_unseen: bool = False) -> "GameState":
        """Deals a standard 52-card Klondike game for testing and simulation."""
        import random

        rng = random.Random(seed)
        deck_ids = list(range(52))
        rng.shuffle(deck_ids)

        idx = 0
        tableau: list[tuple[Card, ...]] = []
        for col in range(7):
            cards: list[Card] = []
            for row in range(col + 1):
                is_top = row == col
                cid = deck_ids[idx]
                idx += 1
                if hide_unseen and not is_top:
                    cards.append(Card.unknown(face_up=False))
                else:
                    cards.append(card_from_id(cid, face_up=is_top))
            tableau.append(tuple(cards))

        stock_cards = tuple(
            Card.unknown(face_up=False) if hide_unseen else card_from_id(cid, face_up=False)
            for cid in deck_ids[idx:]
        )

        return cls(
            stock=stock_cards,
            waste=(),
            tableau=tuple(tableau),
            foundations=((), (), (), ()),
            draw_mode=draw_mode,
            stock_passes=0,
            score=0,
            scoring_mode="standard",
        )
