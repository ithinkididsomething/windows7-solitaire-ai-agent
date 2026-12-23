"""Converts detected board geometry and recognized cards into a GameState."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config.settings import PerceptionConfig
from engine.card import Card
from engine.game_state import GameState
from perception.board_detection import Box, DetectedBoard, detect_board
from perception.card_recognition import CardRecognizer


@dataclass
class ReconstructionResult:
    state: GameState
    board: DetectedBoard
    origin_x: int
    origin_y: int
    warnings: list[str]
    avg_confidence: float

    def card_screen_center(self, pile: str, pile_index: int, card_index: int = -1) -> tuple[int, int]:
        """Resolves a logical pile/card reference to physical screen (x, y) coordinates."""
        if pile == "stock":
            return self.board.to_screen_point(self.board.stock_box, self.origin_x, self.origin_y)
        if pile == "waste":
            return self.board.to_screen_point(self.board.waste_box, self.origin_x, self.origin_y)
        if pile == "foundation":
            return self.board.to_screen_point(
                self.board.foundation_boxes[pile_index], self.origin_x, self.origin_y
            )
        if pile == "tableau":
            cards = self.board.tableau_cards[pile_index]
            if not cards:
                col = self.board.tableau_columns[pile_index]
                # Empty column drop zone sits near the top of the column slot.
                drop = Box(col.x, col.y, col.w, self.board.card_height)
                return self.board.to_screen_point(drop, self.origin_x, self.origin_y)
            idx = card_index if 0 <= card_index < len(cards) else len(cards) - 1
            return self.board.to_screen_point(cards[idx], self.origin_x, self.origin_y)
        raise ValueError(f"Unknown pile type: {pile!r}")


class StateReconstructor:
    """Reconstructs a mathematical GameState from a Solitaire window screenshot."""

    def __init__(
        self,
        recognizer: CardRecognizer | None = None,
        config: PerceptionConfig | None = None,
    ) -> None:
        self.config = config or PerceptionConfig()
        self.recognizer = recognizer or CardRecognizer(config=self.config)

    def reconstruct(
        self,
        image_bgr: np.ndarray,
        origin_x: int = 0,
        origin_y: int = 0,
        draw_mode: int = 1,
        previous_state: GameState | None = None,
        fast_mode: bool = False,
    ) -> ReconstructionResult:
        board = detect_board(image_bgr, self.config)
        warnings: list[str] = []
        confidences: list[float] = []
        use_ocr = not fast_mode

        if not self.recognizer.has_templates:
            warnings.append(
                "Card rank/suit templates are not yet populated in templates/. "
                "Face-up cards will be marked UNKNOWN until templates are calibrated."
            )

        # Stock
        stock_res = self.recognizer.recognize_card(image_bgr, board.stock_box)
        stock_cards: tuple[Card, ...]
        if stock_res.is_empty:
            stock_cards = ()
        else:
            if previous_state is not None and previous_state.stock:
                prev_len = len(previous_state.stock)
            else:
                # On first observation of a non-empty stock, do NOT assume only 1 card remains.
                # Standard Klondike starts with 24 cards in stock.
                prev_len = 24
            stock_cards = tuple(Card.unknown(face_up=False) for _ in range(max(1, prev_len)))

        # Waste: allow selective OCR even in fast_mode because only 1 card changes here on draws.
        seen_ids: dict[int, float] = {}
        waste_res = self.recognizer.recognize_card(
            image_bgr, board.waste_box, full_card_height=board.card_height, run_ocr_if_uncertain=True
        )
        waste_cards: tuple[Card, ...]
        if waste_res.is_empty:
            waste_cards = ()
        else:
            confidences.append(waste_res.confidence)
            if waste_res.card.is_unknown:
                warnings.append("Waste top card could not be confidently recognized (marked UNKNOWN).")
            else:
                seen_ids[waste_res.card.card_id] = waste_res.confidence
            waste_cards = (waste_res.card,)

        # Foundations
        foundations: list[tuple[Card, ...]] = []
        for i, fbox in enumerate(board.foundation_boxes):
            fres = self.recognizer.recognize_card(
                image_bgr, fbox, full_card_height=board.card_height, run_ocr_if_uncertain=use_ocr
            )
            if fres.is_empty:
                foundations.append(())
            else:
                confidences.append(fres.confidence)
                if fres.card.is_unknown:
                    warnings.append(f"Foundation {i + 1} top card is UNKNOWN.")
                    foundations.append((fres.card,))
                else:
                    cid = fres.card.card_id
                    if cid in seen_ids:
                        warnings.append(f"Duplicate card {fres.card} detected in Foundation {i + 1}; marked UNKNOWN.")
                        foundations.append((Card.unknown(face_up=True),))
                    else:
                        seen_ids[cid] = fres.confidence
                        foundations.append(
                            tuple(Card(suit=fres.card.suit, rank=r, face_up=True) for r in range(1, fres.card.rank + 1))
                        )
                        for r in range(1, fres.card.rank + 1):
                            seen_ids[fres.card.suit * 13 + r - 1] = fres.confidence

        # Tableau columns
        tableau: list[tuple[Card, ...]] = []
        for ci, cboxes in enumerate(board.tableau_cards):
            col_cards: list[Card] = []
            for ri, cbox in enumerate(cboxes):
                # Allow selective OCR on top tableau cards too (only runs if template conf < 0.88).
                is_top_card = ri == len(cboxes) - 1
                res = self.recognizer.recognize_card(
                    image_bgr, cbox, full_card_height=board.card_height, run_ocr_if_uncertain=(use_ocr or is_top_card)
                )
                if res.is_empty:
                    continue
                confidences.append(res.confidence)
                card = res.card
                if card.face_up and not card.is_unknown:
                    if card.card_id in seen_ids:
                        warnings.append(
                            f"52-card constraint violation: duplicate {card} at Tableau {ci + 1} card {ri + 1}; marked UNKNOWN."
                        )
                        card = Card.unknown(face_up=True)
                    else:
                        seen_ids[card.card_id] = res.confidence
                elif card.face_up and card.is_unknown:
                    warnings.append(f"Tableau {ci + 1} card {ri + 1} is face-up UNKNOWN.")
                col_cards.append(card)
            tableau.append(tuple(col_cards))

        detected_draw = board.draw_mode_hint or draw_mode
        avg_conf = float(np.mean(confidences)) if confidences else 0.0

        state = GameState(
            stock=stock_cards,
            waste=waste_cards,
            tableau=tuple(tableau),
            foundations=tuple(foundations),
            draw_mode=detected_draw,
            stock_passes=previous_state.stock_passes if previous_state else 0,
            score=previous_state.score if previous_state else None,
            scoring_mode=previous_state.scoring_mode if previous_state else "standard",
        )

        return ReconstructionResult(
            state=state,
            board=board,
            origin_x=origin_x,
            origin_y=origin_y,
            warnings=warnings,
            avg_confidence=avg_conf,
        )
