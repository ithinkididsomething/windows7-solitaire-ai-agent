"""Card representation for Klondike Solitaire.

Suit IDs:
    0 = Hearts (Red)
    1 = Diamonds (Red)
    2 = Clubs (Black)
    3 = Spades (Black)

Rank values:
    1 = Ace
    2..10 = Number cards
    11 = Jack
    12 = Queen
    13 = King

Unique card ID:
    cardID = suit * 13 + rank - 1  (0..51)
    Unknown card: suit=-1, rank=0, card_id=-1
"""

from __future__ import annotations

from dataclasses import dataclass

HEARTS = 0
DIAMONDS = 1
CLUBS = 2
SPADES = 3

SUIT_NAMES = {
    HEARTS: "Hearts",
    DIAMONDS: "Diamonds",
    CLUBS: "Clubs",
    SPADES: "Spades",
}

SUIT_SYMBOLS = {
    HEARTS: "♥",
    DIAMONDS: "♦",
    CLUBS: "♣",
    SPADES: "♠",
}

SUIT_SHORT = {
    HEARTS: "H",
    DIAMONDS: "D",
    CLUBS: "C",
    SPADES: "S",
}

SHORT_TO_SUIT = {v: k for k, v in SUIT_SHORT.items()}
SHORT_TO_SUIT.update({v: k for k, v in SUIT_SYMBOLS.items()})

RANK_NAMES = {
    1: "Ace",
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "10",
    11: "Jack",
    12: "Queen",
    13: "King",
}

RANK_SHORT = {
    1: "A",
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "10",
    11: "J",
    12: "Q",
    13: "K",
}

SHORT_TO_RANK = {v: k for k, v in RANK_SHORT.items()}
SHORT_TO_RANK["T"] = 10


def compute_card_id(suit: int, rank: int) -> int:
    if suit < 0 or rank <= 0:
        return -1
    if not (0 <= suit <= 3 and 1 <= rank <= 13):
        raise ValueError(f"Invalid suit={suit}, rank={rank}")
    return suit * 13 + rank - 1


def card_from_id(card_id: int, face_up: bool = True) -> "Card":
    if card_id < 0:
        return Card.unknown(face_up=face_up)
    if not (0 <= card_id <= 51):
        raise ValueError(f"Invalid card_id={card_id}")
    suit = card_id // 13
    rank = (card_id % 13) + 1
    return Card(suit=suit, rank=rank, face_up=face_up)


@dataclass(frozen=True, slots=True)
class Card:
    """Immutable representation of a single playing card or unknown card."""

    suit: int
    rank: int
    face_up: bool = True

    @property
    def card_id(self) -> int:
        if self.suit < 0 or self.rank <= 0:
            return -1
        return self.suit * 13 + self.rank - 1

    @property
    def is_unknown(self) -> bool:
        return self.suit < 0 or self.rank <= 0

    @property
    def colour(self) -> int:
        """0 = Red (Hearts/Diamonds), 1 = Black (Clubs/Spades), -1 = Unknown."""
        if self.is_unknown:
            return -1
        return 0 if self.suit in (HEARTS, DIAMONDS) else 1

    @property
    def is_red(self) -> bool:
        return self.suit in (HEARTS, DIAMONDS)

    @property
    def is_black(self) -> bool:
        return self.suit in (CLUBS, SPADES)

    @classmethod
    def unknown(cls, face_up: bool = False) -> "Card":
        return cls(suit=-1, rank=0, face_up=face_up)

    def flip(self, face_up: bool) -> "Card":
        if self.face_up == face_up:
            return self
        return Card(suit=self.suit, rank=self.rank, face_up=face_up)

    def short_str(self) -> str:
        if self.is_unknown:
            return "??" if self.face_up else "##"
        prefix = "" if self.face_up else "~"
        return f"{prefix}{RANK_SHORT[self.rank]}{SUIT_SYMBOLS[self.suit]}"

    def ascii_str(self) -> str:
        if self.is_unknown:
            return "??" if self.face_up else "##"
        prefix = "" if self.face_up else "~"
        return f"{prefix}{RANK_SHORT[self.rank]}{SUIT_SHORT[self.suit]}"

    def full_name(self) -> str:
        if self.is_unknown:
            return "Unknown face-up card" if self.face_up else "Hidden card"
        return f"{RANK_NAMES[self.rank]} of {SUIT_NAMES[self.suit]}"

    def __str__(self) -> str:
        return self.short_str()

    @classmethod
    def from_str(cls, text: str, face_up: bool = True) -> "Card":
        s = text.strip()
        if s in ("##", "??", "UNKNOWN", ""):
            return cls.unknown(face_up=(s == "??"))
        if s.startswith("~"):
            face_up = False
            s = s[1:]
        suit_char = s[-1].upper() if s[-1].isalpha() else s[-1]
        rank_str = s[:-1].upper()
        if suit_char not in SHORT_TO_SUIT or rank_str not in SHORT_TO_RANK:
            raise ValueError(f"Cannot parse card string: {text!r}")
        return cls(suit=SHORT_TO_SUIT[suit_char], rank=SHORT_TO_RANK[rank_str], face_up=face_up)


ALL_CARD_IDS: frozenset[int] = frozenset(range(52))


def full_deck(face_up: bool = False) -> list[Card]:
    return [card_from_id(cid, face_up=face_up) for cid in range(52)]
