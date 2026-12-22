"""Card orientation, colour, rank, and suit recognition.

Uses OpenCV template matching against normalized corner glyphs stored in `templates/`.
If a card cannot be confidently recognized, it is explicitly returned as UNKNOWN.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config.settings import TEMPLATES_DIR, PerceptionConfig
from engine.card import CLUBS, DIAMONDS, HEARTS, SPADES, Card
from perception.board_detection import Box

RANK_DIR_MAP = {
    "A": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
}

SUIT_DIR_MAP = {
    "H": HEARTS,
    "D": DIAMONDS,
    "C": CLUBS,
    "S": SPADES,
}

NORM_RANK_SIZE = (24, 32)
NORM_SUIT_SIZE = (24, 24)


@dataclass
class RecognitionResult:
    card: Card
    confidence: float
    is_empty: bool = False


class CardRecognizer:
    """Recognizes playing cards from BGR crops using orientation/colour analysis and templates."""

    def __init__(
        self,
        templates_dir: Path | None = None,
        config: PerceptionConfig | None = None,
    ) -> None:
        self.templates_dir = templates_dir or TEMPLATES_DIR
        self.config = config or PerceptionConfig()
        self.rank_templates: dict[int, list[np.ndarray]] = {}
        self.suit_templates: dict[int, list[np.ndarray]] = {}
        self.load_templates()

    def load_templates(self) -> None:
        """Loads binary rank/suit templates from `templates/ranks` and `templates/suits`."""
        self.rank_templates.clear()
        self.suit_templates.clear()

        ranks_dir = self.templates_dir / "ranks"
        if ranks_dir.exists():
            for path in ranks_dir.glob("*.png"):
                key = path.stem.split("_")[0].upper()
                if key in RANK_DIR_MAP:
                    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, NORM_RANK_SIZE)
                        self.rank_templates.setdefault(RANK_DIR_MAP[key], []).append(img)

        suits_dir = self.templates_dir / "suits"
        if suits_dir.exists():
            for path in suits_dir.glob("*.png"):
                key = path.stem.split("_")[0].upper()
                if key in SUIT_DIR_MAP:
                    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, NORM_SUIT_SIZE)
                        self.suit_templates.setdefault(SUIT_DIR_MAP[key], []).append(img)

    @property
    def has_templates(self) -> bool:
        return bool(self.rank_templates) and bool(self.suit_templates)

    def is_empty_felt(self, crop_bgr: np.ndarray) -> bool:
        """Determines whether a region shows mostly empty green felt."""
        if crop_bgr.size == 0:
            return True
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        lower = np.array(
            [self.config.green_felt_hue_range[0], self.config.green_felt_sat_min, self.config.green_felt_val_min]
        )
        upper = np.array([self.config.green_felt_hue_range[1], 255, 255])
        mask = cv2.inRange(hsv, lower, upper)
        return float(np.mean(mask > 0)) > 0.58

    def is_face_down(self, crop_bgr: np.ndarray, full_card_height: int | None = None) -> bool:
        """Distinguishes a patterned card back from a white face-up card surface.

        In Windows 7 Solitaire:
        - Overlapped face-down cards expose a narrow strip (~0.068 * card_h).
        - Overlapped face-up cards expose a taller strip (~0.221 * card_h) with a
          bright white top header band.
        """
        if crop_bgr.size == 0:
            return True
        h, w = crop_bgr.shape[:2]
        if full_card_height and h < int(full_card_height * 0.13):
            return True

        # Check the upper header band (x: 22%..78%) avoiding corner artwork and side borders.
        x1 = max(0, int(w * 0.22))
        x2 = min(w, max(x1 + 2, int(w * 0.78)))
        y_top_end = min(h, max(6, int((full_card_height or h) * 0.10)))
        header = crop_bgr[:y_top_end, x1:x2]
        if header.size == 0:
            return True
        hsv = cv2.cvtColor(header, cv2.COLOR_BGR2HSV)
        white_ratio = float(np.mean((hsv[:, :, 1] < 40) & (hsv[:, :, 2] > 205)))
        if white_ratio > 0.55:
            return False
        return float(np.mean(hsv[:, :, 1])) > self.config.face_down_sat_threshold

    def _crop_to_ink(self, mask: np.ndarray, out_size: tuple[int, int]) -> np.ndarray:
        """Tightly crops a binary ink mask to its nonzero bounding box and resizes."""
        ys, xs = np.where(mask > 0)
        if ys.size < 6:
            return cv2.resize(mask, out_size)
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        cropped = mask[y1:y2, x1:x2]
        return cv2.resize(cropped, out_size, interpolation=cv2.INTER_AREA)

    def _ink_mask(self, roi_bgr: np.ndarray) -> np.ndarray:
        """Produces a crisp binary ink mask capturing both red and black card glyphs."""
        min_ch = np.min(roi_bgr, axis=2)
        return (min_ch < 165).astype(np.uint8) * 255

    def extract_corner_crops(
        self,
        card_bgr: np.ndarray,
        full_card_height: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extracts shift-invariant normalized rank and suit glyphs from the top-left corner."""
        h, w = card_bgr.shape[:2]
        ref_h = full_card_height if full_card_height and full_card_height > 0 else h

        # Locate the card's actual white interior top edge so slight box offsets don't shift ROIs.
        top_scan = card_bgr[: min(h, max(12, int(ref_h * 0.10))), int(w * 0.10) : max(int(w * 0.10) + 2, int(w * 0.50))]
        y_off = 0
        if top_scan.size > 0:
            white_rows = np.where(np.mean(np.min(top_scan, axis=2) > 210, axis=1) > 0.70)[0]
            if white_rows.size > 0:
                y_off = int(white_rows[0])

        # Rank sits right below the white top edge; suit sits directly below the rank.
        r_y1 = min(h - 2, max(0, y_off + int(ref_h * 0.015)))
        r_y2 = min(h, max(r_y1 + 4, y_off + int(ref_h * 0.145)))
        s_y1 = min(h - 2, max(0, y_off + int(ref_h * 0.145)))
        s_y2 = min(h, max(s_y1 + 4, y_off + int(ref_h * 0.275)))
        x1 = max(0, int(w * 0.02))
        x2 = min(w, max(x1 + 4, int(w * 0.22)))

        rank_roi = card_bgr[r_y1:r_y2, x1:x2]
        suit_roi = card_bgr[s_y1:s_y2, x1:x2]

        rank_mask = self._ink_mask(rank_roi) if rank_roi.size > 0 else np.zeros((16, 16), dtype=np.uint8)
        suit_mask = self._ink_mask(suit_roi) if suit_roi.size > 0 else np.zeros((16, 16), dtype=np.uint8)

        return self._crop_to_ink(rank_mask, NORM_RANK_SIZE), self._crop_to_ink(suit_mask, NORM_SUIT_SIZE)

    def detect_ink_colour(self, card_bgr: np.ndarray, full_card_height: int | None = None) -> int:
        """Returns 0 for red ink (Hearts/Diamonds), 1 for black ink (Clubs/Spades), -1 if unclear."""
        h, w = card_bgr.shape[:2]
        ref_h = full_card_height if full_card_height and full_card_height > 0 else h
        roi = card_bgr[int(ref_h * 0.05) : min(h, max(2, int(ref_h * 0.32))), int(w * 0.025) : min(w, max(2, int(w * 0.24)))]
        if roi.size == 0:
            return -1
        b, g, r = cv2.split(roi)
        red_pixels = int(np.count_nonzero((r > 135) & (r.astype(int) - g.astype(int) > 45) & (r.astype(int) - b.astype(int) > 45)))
        dark_pixels = int(np.count_nonzero((r < 85) & (g < 85) & (b < 85)))
        if red_pixels > dark_pixels and red_pixels > 8:
            return 0
        if dark_pixels > red_pixels and dark_pixels > 8:
            return 1
        return -1

    def _best_template_match(
        self,
        glyph: np.ndarray,
        bank: dict[int, list[np.ndarray]],
        allowed_keys: tuple[int, ...] | None = None,
    ) -> tuple[int, float]:
        best_key = -1
        best_score = -1.0
        for key, templates in bank.items():
            if allowed_keys is not None and key not in allowed_keys:
                continue
            for tmpl in templates:
                res = cv2.matchTemplate(glyph, tmpl, cv2.TM_CCOEFF_NORMED)
                score = float(np.max(res))
                if score > best_score:
                    best_score = score
                    best_key = key
        return best_key, best_score

    def recognize_card(
        self,
        image_bgr: np.ndarray,
        box: Box,
        full_card_height: int | None = None,
    ) -> RecognitionResult:
        """Recognizes a single card inside `box` of `image_bgr`."""
        h, w = image_bgr.shape[:2]
        # Allow reading up to full_card_height for overlapped cards when extracting suit/rank
        crop_y2 = min(h, box.y + (full_card_height or box.h)) if full_card_height else min(h, box.y2)
        crop = image_bgr[max(0, box.y) : min(h, box.y2), max(0, box.x) : min(w, box.x2)]
        if self.is_empty_felt(crop):
            return RecognitionResult(card=Card.unknown(face_up=False), confidence=1.0, is_empty=True)

        if self.is_face_down(crop, full_card_height=full_card_height):
            return RecognitionResult(card=Card.unknown(face_up=False), confidence=0.95, is_empty=False)

        # Card is face-up; if templates are missing or confidence is low, return UNKNOWN (never guess!).
        if not self.has_templates:
            return RecognitionResult(card=Card.unknown(face_up=True), confidence=0.0, is_empty=False)

        # For overlapped face-up cards, allow the corner crop to peek slightly into the band bottom
        corner_src = image_bgr[max(0, box.y) : crop_y2, max(0, box.x) : min(w, box.x2)]
        colour = self.detect_ink_colour(corner_src, full_card_height=full_card_height)
        rank_glyph, suit_glyph = self.extract_corner_crops(corner_src, full_card_height=full_card_height)
        allowed_suits = (HEARTS, DIAMONDS) if colour == 0 else (CLUBS, SPADES) if colour == 1 else None

        rank, r_conf = self._best_template_match(rank_glyph, self.rank_templates)
        suit, s_conf = self._best_template_match(suit_glyph, self.suit_templates, allowed_keys=allowed_suits)
        conf = min(r_conf, s_conf)

        if rank < 1 or suit < 0 or conf < self.config.card_match_threshold:
            return RecognitionResult(card=Card.unknown(face_up=True), confidence=max(0.0, conf), is_empty=False)

        return RecognitionResult(card=Card(suit=suit, rank=rank, face_up=True), confidence=conf, is_empty=False)

    def save_template(
        self,
        card_bgr: np.ndarray,
        rank_label: str,
        suit_label: str,
        full_card_height: int | None = None,
    ) -> None:
        """Saves normalized rank/suit templates extracted from a real card crop."""
        rank_glyph, suit_glyph = self.extract_corner_crops(card_bgr, full_card_height=full_card_height)
        ranks_dir = self.templates_dir / "ranks"
        suits_dir = self.templates_dir / "suits"
        ranks_dir.mkdir(parents=True, exist_ok=True)
        suits_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ranks_dir / f"{rank_label.upper()}.png"), rank_glyph)
        cv2.imwrite(str(suits_dir / f"{suit_label.upper()}.png"), suit_glyph)
        self.load_templates()
