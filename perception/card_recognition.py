"""Hybrid card recognition: boundary-aware cropping + multi-template + Tesseract OCR.

Three explicit non-card states are distinguished:
  - empty felt      (status='empty')
  - face-down card  (status='face_down')
  - visible unknown (status='unknown_visible')

Primary templates from real Windows 7 Solitaire screenshots live in `templates/`.
Fallback public-domain reference templates live in `assets/`.
Tesseract OCR is invoked selectively on uncertain ranks to keep latency low.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config.settings import BASE_DIR, TEMPLATES_DIR, PerceptionConfig
from engine.card import CLUBS, DIAMONDS, HEARTS, RANK_SHORT, SPADES, SUIT_NAMES, Card
from perception.board_detection import Box

ASSETS_DIR = BASE_DIR / "assets"

RANK_DIR_MAP = {
    "A": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "10": 10, "J": 11, "Q": 12, "K": 13,
}
SUIT_DIR_MAP = {"H": HEARTS, "D": DIAMONDS, "C": CLUBS, "S": SPADES}

NORM_RANK_SIZE = (28, 36)
NORM_SUIT_SIZE = (28, 28)

OCR_CONFUSION_MAP = {
    "A": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "10": 10, "1": 10, "IO": 10, "I0": 10, "1O": 10,
    "J": 11, "I": 11, "L": 11,
    "Q": 12, "O": 12, "0": 12,
    "K": 13, "H": 13,
}

DEFAULT_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


def _find_tesseract() -> str | None:
    if DEFAULT_TESSERACT.exists():
        return str(DEFAULT_TESSERACT)
    return shutil.which("tesseract")


@dataclass
class RecognitionResult:
    card: Card
    confidence: float
    is_empty: bool = False
    rank_confidence: float = 0.0
    suit_confidence: float = 0.0
    colour: int = -1
    ocr_rank: int = -1
    template_rank: int = -1
    recognition_method: str = "none"
    status: str = "unknown_visible"  # "recognized" | "face_down" | "empty" | "unknown_visible"

    def to_dict(self) -> dict:
        colour_str = "red" if self.colour == 0 else "black" if self.colour == 1 else "unknown"
        return {
            "card": self.card.ascii_str(),
            "rank": self.card.rank if not self.card.is_unknown else None,
            "suit": SUIT_NAMES.get(self.card.suit) if not self.card.is_unknown else None,
            "colour": colour_str,
            "rank_confidence": round(self.rank_confidence, 3),
            "suit_confidence": round(self.suit_confidence, 3),
            "overall_confidence": round(self.confidence, 3),
            "recognition_method": self.recognition_method,
            "status": self.status,
            "verified": self.status == "recognized" and self.confidence >= 0.78,
        }


class CardRecognizer:
    """Hybrid multi-template + selective OCR playing card recognizer."""

    def __init__(
        self,
        templates_dir: Path | None = None,
        assets_dir: Path | None = None,
        config: PerceptionConfig | None = None,
        enable_ocr: bool = True,
    ) -> None:
        self.templates_dir = templates_dir or TEMPLATES_DIR
        self.assets_dir = assets_dir or ASSETS_DIR
        self.config = config or PerceptionConfig()
        self.enable_ocr = enable_ocr
        self._tesseract_bin = _find_tesseract() if enable_ocr else None

        # Primary (real Windows 7 Solitaire) templates
        self.rank_templates: dict[int, list[np.ndarray]] = {}
        self.suit_templates: dict[int, list[np.ndarray]] = {}
        # Secondary (CC0 public-domain deck) fallback templates
        self.fallback_rank_templates: dict[int, list[np.ndarray]] = {}
        self.fallback_suit_templates: dict[int, list[np.ndarray]] = {}
        # Partial top-half suit templates for overlapped tableau cards
        self.suit_top_templates: dict[int, list[np.ndarray]] = {}
        # Bounded crop-hash cache prevents endlessly re-running OCR/matching on unchanged images
        self._result_cache: dict[str, RecognitionResult] = {}
        self._max_cache_entries: int = 512

        self.load_templates()

    def _load_bank(self, folder: Path, key_map: dict[str, int], size: tuple[int, int]) -> dict[int, list[np.ndarray]]:
        bank: dict[int, list[np.ndarray]] = {}
        if not folder.exists():
            return bank
        for path in sorted(folder.glob("*.png")):
            key_str = path.stem.split("_")[0].upper()
            if key_str not in key_map:
                continue
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            bank.setdefault(key_map[key_str], []).append(img)
        return bank

    def load_templates(self) -> None:
        """Loads primary Windows 7 templates and secondary CC0 reference fallback templates."""
        self._result_cache.clear()
        self.rank_templates = self._load_bank(self.templates_dir / "ranks", RANK_DIR_MAP, NORM_RANK_SIZE)
        self.suit_templates = self._load_bank(self.templates_dir / "suits", SUIT_DIR_MAP, NORM_SUIT_SIZE)
        self.fallback_rank_templates = self._load_bank(self.assets_dir / "rank_templates", RANK_DIR_MAP, NORM_RANK_SIZE)
        self.fallback_suit_templates = self._load_bank(self.assets_dir / "suit_templates", SUIT_DIR_MAP, NORM_SUIT_SIZE)

        # Build top-half suit templates automatically from full suit templates
        self.suit_top_templates.clear()
        for src_bank in (self.suit_templates, self.fallback_suit_templates):
            for s, tlist in src_bank.items():
                for tmpl in tlist:
                    half = tmpl[: tmpl.shape[0] // 2, :]
                    half_resized = cv2.resize(half, NORM_SUIT_SIZE, interpolation=cv2.INTER_AREA)
                    self.suit_top_templates.setdefault(s, []).append(half_resized)

    @property
    def has_templates(self) -> bool:
        return bool(self.rank_templates or self.fallback_rank_templates) and bool(
            self.suit_templates or self.fallback_suit_templates
        )

    def is_empty_felt(self, crop_bgr: np.ndarray) -> bool:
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
        if crop_bgr.size == 0:
            return True
        h, w = crop_bgr.shape[:2]
        if full_card_height and h < int(full_card_height * 0.13):
            return True
        # Inspect the thin pure-white top margin above face-card artwork (avoids tree/castle pictures
        # on K/Q/J cards being misclassified as patterned card backs).
        x1 = max(0, int(w * 0.18))
        x2 = min(w, max(x1 + 2, int(w * 0.82)))
        y_top_end = min(h, max(10, int((full_card_height or h) * 0.14)))
        header = crop_bgr[:y_top_end, x1:x2]
        if header.size == 0:
            return True
        hsv = cv2.cvtColor(header, cv2.COLOR_BGR2HSV)
        # Ignore any green felt margin above the card's actual top edge
        non_felt = ~((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 30))
        if np.count_nonzero(non_felt) < 12:
            # Expand scan slightly downward if top edge sat in green felt margin
            y_top_end2 = min(h, max(12, int((full_card_height or h) * 0.24)))
            header = crop_bgr[:y_top_end2, x1:x2]
            hsv = cv2.cvtColor(header, cv2.COLOR_BGR2HSV)
            non_felt = ~((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 30))
            if np.count_nonzero(non_felt) < 12:
                return True
        nf_sat = hsv[:, :, 1][non_felt]
        nf_val = hsv[:, :, 2][non_felt]
        # Card backs are heavily blue-saturated; white card headers have high value & low saturation
        white_ratio = float(np.mean((nf_sat < 55) & (nf_val > 195)))
        if white_ratio > 0.35:
            return False
        return float(np.mean(nf_sat)) > self.config.face_down_sat_threshold

    def _ink_mask(self, roi_bgr: np.ndarray) -> np.ndarray:
        min_ch = np.min(roi_bgr, axis=2)
        return (min_ch < 165).astype(np.uint8) * 255

    def _crop_to_ink_padded(self, mask: np.ndarray, out_size: tuple[int, int]) -> np.ndarray:
        """Tightly crops binary ink mask, preserves aspect ratio via centered padding, and resizes."""
        ys, xs = np.where(mask > 0)
        if ys.size < 6:
            return np.zeros((out_size[1], out_size[0]), dtype=np.uint8)
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        glyph = mask[y1:y2, x1:x2]
        gh, gw = glyph.shape[:2]
        ow, oh = out_size
        scale = min((ow - 2) / max(1, gw), (oh - 2) / max(1, gh))
        nw = max(1, int(round(gw * scale)))
        nh = max(1, int(round(gh * scale)))
        resized = cv2.resize(glyph, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((oh, ow), dtype=np.uint8)
        oy = (oh - nh) // 2
        ox = (ow - nw) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
        return canvas

    def extract_corner_crops(
        self,
        card_bgr: np.ndarray,
        full_card_height: int | None = None,
        visible_height: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Extracts normalized (rank_glyph, suit_glyph, is_partial_suit).

        Uses vertical ink-projection to separate the rank band and suit band cleanly,
        eliminating brittle percentage offsets across full and overlapped cards.
        """
        h, w = card_bgr.shape[:2]
        ref_h = full_card_height if full_card_height and full_card_height > 0 else h
        vis_h = min(h, visible_height) if visible_height and visible_height > 0 else h

        # Align vertically to the card's white interior top edge.
        top_scan = card_bgr[: min(vis_h, max(12, int(ref_h * 0.10))), int(w * 0.10) : max(int(w * 0.10) + 2, int(w * 0.50))]
        y_off = 0
        if top_scan.size > 0:
            white_rows = np.where(np.mean(np.min(top_scan, axis=2) > 210, axis=1) > 0.70)[0]
            if white_rows.size > 0:
                y_off = int(white_rows[0])

        x1 = max(0, int(w * 0.02))
        x2 = min(w, max(x1 + 4, int(w * 0.22)))
        scan_y2 = min(vis_h, max(y_off + 12, y_off + int(ref_h * 0.30)))
        corner = card_bgr[y_off:scan_y2, x1:x2]
        if corner.size == 0:
            empty = np.zeros((NORM_RANK_SIZE[1], NORM_RANK_SIZE[0]), dtype=np.uint8)
            empty_s = np.zeros((NORM_SUIT_SIZE[1], NORM_SUIT_SIZE[0]), dtype=np.uint8)
            return empty, empty_s, False

        corner_mask = self._ink_mask(corner)
        # Split into contiguous vertical ink bands (Rank = first tall band, Suit = second band)
        row_counts = np.sum(corner_mask > 0, axis=1)
        bands: list[tuple[int, int]] = []
        in_band = False
        bstart = 0
        for ry, cnt in enumerate(row_counts):
            if cnt >= 2 and not in_band:
                in_band = True
                bstart = ry
            elif cnt < 2 and in_band:
                in_band = False
                if ry - bstart >= 6:
                    bands.append((bstart, ry))
        if in_band and len(row_counts) - bstart >= 6:
            bands.append((bstart, len(row_counts)))

        if len(bands) >= 2:
            r_y1, r_y2 = bands[0]
            s_y1, s_y2 = bands[1]
            rank_mask = corner_mask[r_y1:r_y2, :]
            suit_mask = corner_mask[s_y1:s_y2, :]
            # If the suit band runs straight into the bottom edge of an overlapped strip, mark partial.
            is_partial_suit = (vis_h < int(ref_h * 0.35)) and (s_y2 >= corner_mask.shape[0] - 2)
        else:
            # Fallback to proportional split if bands touch or only one is visible
            split_y = min(corner_mask.shape[0] - 2, max(4, int(ref_h * 0.145)))
            rank_mask = corner_mask[:split_y, :]
            suit_mask = corner_mask[split_y:, :]
            is_partial_suit = vis_h < int(ref_h * 0.30)

        return (
            self._crop_to_ink_padded(rank_mask, NORM_RANK_SIZE),
            self._crop_to_ink_padded(suit_mask, NORM_SUIT_SIZE),
            is_partial_suit,
        )

    def detect_ink_colour(self, card_bgr: np.ndarray, full_card_height: int | None = None) -> int:
        h, w = card_bgr.shape[:2]
        ref_h = full_card_height if full_card_height and full_card_height > 0 else h
        roi = card_bgr[int(ref_h * 0.02) : min(h, max(2, int(ref_h * 0.24))), int(w * 0.02) : min(w, max(2, int(w * 0.23)))]
        if roi.size == 0:
            return -1
        b, g, r = cv2.split(roi)
        red_px = int(np.count_nonzero((r > 135) & (r.astype(int) - g.astype(int) > 45) & (r.astype(int) - b.astype(int) > 45)))
        dark_px = int(np.count_nonzero((r < 85) & (g < 85) & (b < 85)))
        if red_px > dark_px and red_px > 6:
            return 0
        if dark_px > red_px and dark_px > 6:
            return 1
        return -1

    def _match_bank(
        self,
        glyph: np.ndarray,
        bank: dict[int, list[np.ndarray]],
        allowed_keys: tuple[int, ...] | None = None,
    ) -> tuple[int, float]:
        if np.count_nonzero(glyph) < 8:
            return -1, 0.0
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
        return best_key, max(0.0, best_score)

    def ocr_rank(self, rank_glyph: np.ndarray) -> int:
        """Runs Tesseract OCR on an upscaled binary rank glyph (single-character mode)."""
        if not self._tesseract_bin or np.count_nonzero(rank_glyph) < 8:
            return -1
        # Invert so dark text sits on clean white padded background (Tesseract preferred).
        inv = 255 - rank_glyph
        padded = cv2.copyMakeBorder(inv, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
        upscaled = cv2.resize(padded, (0, 0), fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tmp_path = Path(tf.name)
            cv2.imwrite(str(tmp_path), upscaled)
            proc = subprocess.run(
                [
                    self._tesseract_bin,
                    str(tmp_path),
                    "stdout",
                    "--psm", "10",
                    "-c", "tessedit_char_whitelist=A234567890JQK",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            tmp_path.unlink(missing_ok=True)
            txt = proc.stdout.strip().upper().replace(" ", "")
            if txt in OCR_CONFUSION_MAP:
                return OCR_CONFUSION_MAP[txt]
            if len(txt) >= 2 and "0" in txt and "1" in txt:
                return 10
        except Exception:
            pass
        return -1

    def recognize_card(
        self,
        image_bgr: np.ndarray,
        box: Box,
        full_card_height: int | None = None,
        run_ocr_if_uncertain: bool = True,
    ) -> RecognitionResult:
        h, w = image_bgr.shape[:2]
        vis_crop = image_bgr[max(0, box.y) : min(h, box.y2), max(0, box.x) : min(w, box.x2)]

        if self.is_empty_felt(vis_crop):
            return RecognitionResult(
                card=Card.unknown(face_up=False),
                confidence=1.0,
                is_empty=True,
                status="empty",
                recognition_method="felt_mask",
            )

        if self.is_face_down(vis_crop, full_card_height=full_card_height):
            return RecognitionResult(
                card=Card.unknown(face_up=False),
                confidence=0.95,
                is_empty=False,
                status="face_down",
                recognition_method="card_back",
            )

        if not self.has_templates:
            return RecognitionResult(
                card=Card.unknown(face_up=True),
                confidence=0.0,
                is_empty=False,
                status="unknown_visible",
                recognition_method="no_templates",
            )

        # Recognition loop guard: return cached result for identical unchanged crops
        thumb = cv2.resize(vis_crop, (16, 16), interpolation=cv2.INTER_NEAREST)
        cache_key = f"{run_ocr_if_uncertain}:{vis_crop.shape[0]}:{hash(thumb.tobytes())}"
        cached = self._result_cache.get(cache_key)
        if cached is not None:
            return cached

        colour = self.detect_ink_colour(vis_crop, full_card_height=full_card_height)
        rank_glyph, suit_glyph, is_partial_suit = self.extract_corner_crops(
            vis_crop,
            full_card_height=full_card_height,
            visible_height=vis_crop.shape[0],
        )

        # Rank matching: primary Windows 7 templates first, CC0 fallback second
        rank, r_conf = self._match_bank(rank_glyph, self.rank_templates)
        fb_rank, fb_r_conf = self._match_bank(rank_glyph, self.fallback_rank_templates)
        method_parts = ["template"]
        if fb_r_conf > r_conf + 0.08:
            rank, r_conf = fb_rank, fb_r_conf
            method_parts = ["cc0_fallback"]

        # Selective OCR when template match is uncertain (< 0.88)
        ocr_r = -1
        if run_ocr_if_uncertain and self.enable_ocr and r_conf < 0.88:
            ocr_r = self.ocr_rank(rank_glyph)
            if ocr_r > 0:
                method_parts.append("ocr")
                if ocr_r == rank:
                    r_conf = min(0.99, r_conf + 0.14)
                elif r_conf < 0.65:
                    rank = ocr_r
                    r_conf = 0.78
                elif {ocr_r, rank} <= {3, 5, 6, 8, 9} and r_conf < 0.85:
                    # Template silhouettes for 3/5/6/8/9 frequently collide; trust clean OCR.
                    rank = ocr_r
                    r_conf = 0.82
                else:
                    # Disagreement lowers confidence explicitly
                    r_conf = max(0.0, r_conf - 0.18)

        # Suit matching constrained by detected ink colour (never guessed from colour alone!)
        allowed_suits = (HEARTS, DIAMONDS) if colour == 0 else (CLUBS, SPADES) if colour == 1 else None
        suit_bank = self.suit_top_templates if is_partial_suit else self.suit_templates
        suit, s_conf = self._match_bank(suit_glyph, suit_bank, allowed_keys=allowed_suits)
        if is_partial_suit:
            # Many overlapped Win7 cards expose ~75-90% of the suit pip; compare full templates too.
            full_suit, full_s_conf = self._match_bank(suit_glyph, self.suit_templates, allowed_keys=allowed_suits)
            if full_s_conf > s_conf:
                suit, s_conf = full_suit, full_s_conf
        else:
            fb_suit, fb_s_conf = self._match_bank(suit_glyph, self.fallback_suit_templates, allowed_keys=allowed_suits)
            if fb_s_conf > s_conf + 0.08:
                suit, s_conf = fb_suit, fb_s_conf

        overall = min(r_conf, s_conf) if (rank > 0 and suit >= 0) else 0.0
        threshold = self.config.card_match_threshold
        if is_partial_suit:
            # Slightly relaxed suit threshold for overlapped top-half pips
            ok = rank > 0 and suit >= 0 and r_conf >= threshold and s_conf >= 0.60
        else:
            ok = rank > 0 and suit >= 0 and overall >= threshold

        if not ok:
            res = RecognitionResult(
                card=Card.unknown(face_up=True),
                confidence=overall,
                is_empty=False,
                rank_confidence=r_conf,
                suit_confidence=s_conf,
                colour=colour,
                ocr_rank=ocr_r,
                template_rank=rank,
                recognition_method="+".join(method_parts),
                status="unknown_visible",
            )
        else:
            res = RecognitionResult(
                card=Card(suit=suit, rank=rank, face_up=True),
                confidence=overall,
                is_empty=False,
                rank_confidence=r_conf,
                suit_confidence=s_conf,
                colour=colour,
                ocr_rank=ocr_r,
                template_rank=rank,
                recognition_method="+".join(method_parts),
                status="recognized",
            )
        if len(self._result_cache) < self._max_cache_entries:
            self._result_cache[cache_key] = res
        return res

    def save_template(
        self,
        card_bgr: np.ndarray,
        rank_label: str,
        suit_label: str,
        full_card_height: int | None = None,
        sample_index: int | None = None,
        save_suit: bool = True,
    ) -> None:
        """Saves aspect-ratio-preserving rank/suit templates without overwriting samples."""
        rank_glyph, suit_glyph, is_partial = self.extract_corner_crops(
            card_bgr,
            full_card_height=full_card_height,
            visible_height=card_bgr.shape[0],
        )
        ranks_dir = self.templates_dir / "ranks"
        suits_dir = self.templates_dir / "suits"
        ranks_dir.mkdir(parents=True, exist_ok=True)
        suits_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"_{sample_index}" if sample_index is not None else ""
        if np.count_nonzero(rank_glyph) >= 8:
            cv2.imwrite(str(ranks_dir / f"{rank_label.upper()}{suffix}.png"), rank_glyph)
        if save_suit and not is_partial and np.count_nonzero(suit_glyph) >= 8:
            cv2.imwrite(str(suits_dir / f"{suit_label.upper()}{suffix}.png"), suit_glyph)
        self.load_templates()
