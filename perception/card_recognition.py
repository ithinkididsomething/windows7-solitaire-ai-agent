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
from engine.card import CLUBS, DIAMONDS, HEARTS, SPADES, SUIT_NAMES, Card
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

RANK_NAME_TO_INT = {
    "ace": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "10": 10, "jack": 11, "queen": 12, "king": 13,
}
SUIT_NAME_TO_INT = {"hearts": HEARTS, "diamonds": DIAMONDS, "clubs": CLUBS, "spades": SPADES}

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
    """Hybrid multi-template + IoU + selective OCR playing card recognizer."""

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

        # Primary (real Windows 7 Solitaire) templates: (gray_img, binary_bool)
        self.rank_templates: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        self.suit_templates: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        # Secondary (CC0 public-domain deck) fallback templates
        self.fallback_rank_templates: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        self.fallback_suit_templates: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        # All 52 individual card assets loaded from assets/card_references/<suit>/<rank>_of_<suit>.png
        # Mapped by card_id = suit * 13 + rank - 1 -> (rank_glyph, suit_glyph, full_thumb_gray)
        self.card_references: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.card_ref_rank_bank: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        self.card_ref_suit_bank: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        # Partial top-crop suit templates (multi-fraction, aspect-preserved) for overlapped tableau cards
        self.suit_top_templates: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        # Pre-packed vectorized banks for ultra-fast dot-product correlation + IoU matching
        self._vec_banks: dict[int, tuple[list[int], np.ndarray, np.ndarray]] = {}
        # Bounded crop-hash cache prevents endlessly re-running OCR/matching on unchanged images
        self._result_cache: dict[str, RecognitionResult] = {}
        self._max_cache_entries: int = 512

        self.load_templates()

    def _pack_bank(
        self,
        bank: dict[int, list[tuple[np.ndarray, np.ndarray]]],
    ) -> tuple[list[int], np.ndarray, np.ndarray]:
        keys: list[int] = []
        norm_rows: list[np.ndarray] = []
        bin_rows: list[np.ndarray] = []
        for k, items in bank.items():
            for gray, bmask in items:
                flat = gray.astype(np.float32).ravel()
                centered = flat - float(flat.mean())
                denom = float(np.linalg.norm(centered))
                if denom < 1e-5:
                    continue
                keys.append(k)
                norm_rows.append(centered / denom)
                bin_rows.append(bmask.ravel())
        if not keys:
            return [], np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=bool)
        return keys, np.vstack(norm_rows), np.vstack(bin_rows)

    def _load_bank(
        self,
        folder: Path,
        key_map: dict[str, int],
        size: tuple[int, int],
    ) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
        bank: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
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
            bank.setdefault(key_map[key_str], []).append((img, img > 127))
        return bank

    def _read_card_bgr_white_bg(self, path: Path) -> np.ndarray | None:
        """Reads a card reference PNG (compositing alpha transparency over solid white)."""
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 4:
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            bgr = img[:, :, :3].astype(np.float32)
            comp = bgr * alpha + 255.0 * (1.0 - alpha)
            return comp.astype(np.uint8)
        return img[:, :, :3]

    def _load_card_references(self) -> None:
        """Loads all 52 individual card reference images from assets/card_references/."""
        self.card_references.clear()
        self.card_ref_rank_bank.clear()
        self.card_ref_suit_bank.clear()
        refs_root = self.assets_dir / "card_references"
        if not refs_root.exists():
            return
        for suit_name, suit_id in SUIT_NAME_TO_INT.items():
            suit_dir = refs_root / suit_name
            if not suit_dir.exists():
                continue
            for rank_name, rank_val in RANK_NAME_TO_INT.items():
                card_path = suit_dir / f"{rank_name}_of_{suit_name}.png"
                if not card_path.exists():
                    continue
                bgr = self._read_card_bgr_white_bg(card_path)
                if bgr is None or bgr.size == 0:
                    continue
                rg, sg, _ = self.extract_corner_crops(bgr, full_card_height=bgr.shape[0], visible_height=bgr.shape[0])
                thumb = cv2.cvtColor(cv2.resize(bgr, (32, 46), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                card_id = suit_id * 13 + rank_val - 1
                self.card_references[card_id] = (rg, sg, thumb)
                if np.count_nonzero(rg) >= 16:
                    self.card_ref_rank_bank.setdefault(rank_val, []).append((rg, rg > 127))
                if np.count_nonzero(sg) >= 16:
                    self.card_ref_suit_bank.setdefault(suit_id, []).append((sg, sg > 127))

    @property
    def loaded_card_reference_count(self) -> int:
        return len(self.card_references)

    def load_templates(self) -> None:
        """Loads primary Windows 7 templates, all 52 card reference assets, and fallback banks."""
        self._result_cache.clear()
        self.rank_templates = self._load_bank(self.templates_dir / "ranks", RANK_DIR_MAP, NORM_RANK_SIZE)
        self.suit_templates = self._load_bank(self.templates_dir / "suits", SUIT_DIR_MAP, NORM_SUIT_SIZE)
        self.fallback_rank_templates = self._load_bank(self.assets_dir / "rank_templates", RANK_DIR_MAP, NORM_RANK_SIZE)
        self.fallback_suit_templates = self._load_bank(self.assets_dir / "suit_templates", SUIT_DIR_MAP, NORM_SUIT_SIZE)
        self._load_card_references()

        # Merge extracted 52-card corner references into the secondary fallback banks
        for r, items in self.card_ref_rank_bank.items():
            self.fallback_rank_templates.setdefault(r, []).extend(items)
        for s, items in self.card_ref_suit_bank.items():
            self.fallback_suit_templates.setdefault(s, []).extend(items)

        # Build multi-fraction, aspect-preserved top-crop suit templates for overlapped cards.
        # Prefer primary Windows 7 suit pips exclusively so foreign card styles never collide.
        self.suit_top_templates.clear()
        cut_fracs = (0.38, 0.44, 0.52, 0.60, 0.70, 0.82)
        for s in (HEARTS, DIAMONDS, CLUBS, SPADES):
            src_list = self.suit_templates.get(s) or self.fallback_suit_templates.get(s) or []
            for tmpl, _ in src_list:
                # Re-extract tight ink bounding box so cuts are relative to actual ink height
                ys, xs = np.where(tmpl > 127)
                if ys.size < 10:
                    continue
                tight = tmpl[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
                th = tight.shape[0]
                for frac in cut_fracs:
                    cut = max(4, int(round(th * frac)))
                    part = self._crop_to_ink_padded(tight[:cut, :], NORM_SUIT_SIZE)
                    if np.count_nonzero(part) >= 12:
                        self.suit_top_templates.setdefault(s, []).append((part, part > 127))

        # Pack vectorized lookup matrices keyed by id(bank)
        self._vec_banks = {
            id(self.rank_templates): self._pack_bank(self.rank_templates),
            id(self.suit_templates): self._pack_bank(self.suit_templates),
            id(self.fallback_rank_templates): self._pack_bank(self.fallback_rank_templates),
            id(self.fallback_suit_templates): self._pack_bank(self.fallback_suit_templates),
            id(self.suit_top_templates): self._pack_bank(self.suit_top_templates),
        }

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
        """Distinguishes patterned card backs (including Stock) from face-up cards (including K/Q/J)."""
        if crop_bgr.size == 0:
            return True
        h, w = crop_bgr.shape[:2]
        # Narrow overlapped tableau strips (~0.068 * card_h) are always face-down.
        if full_card_height and h < int(full_card_height * 0.13):
            return True

        # Check the top-left corner area FIRST: on ANY face-up card (even K/Q/J with rich artwork),
        # the top-left corner (x: 4..18%, y: 4..20%) is a bright white surface with crisp red/black ink
        # and almost NO blue card-back pattern pixels.
        is_full_card = (full_card_height is None) or (h >= int(full_card_height * 0.65))
        if is_full_card:
            ix1, ix2 = max(0, int(w * 0.14)), min(w, max(2, int(w * 0.86)))
            iy1, iy2 = max(0, int(h * 0.10)), min(h, max(2, int(h * 0.90)))
            inner = crop_bgr[iy1:iy2, ix1:ix2]
            if inner.size > 0:
                ihsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
                # Classic Windows 7 Solitaire card back is dense patterned blue across the whole card.
                blue_back = (ihsv[:, :, 0] >= 95) & (ihsv[:, :, 0] <= 135) & (ihsv[:, :, 1] >= 70)
                if float(np.mean(blue_back)) > 0.30:
                    # Extra guard: winter K♠/Q♠ scenes have some pale sky blue, so check bottom-right
                    # corner too — a real card back has blue pattern in BOTH top-left and bottom-right.
                    cx1, cx2 = max(0, int(w * 0.04)), min(w, max(2, int(w * 0.22)))
                    cy1, cy2 = max(0, int(h * 0.04)), min(h, max(2, int(h * 0.22)))
                    tl_hsv = cv2.cvtColor(crop_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2HSV)
                    tl_blue = (tl_hsv[:, :, 0] >= 95) & (tl_hsv[:, :, 0] <= 135) & (tl_hsv[:, :, 1] >= 65)
                    if float(np.mean(tl_blue)) > 0.15:
                        return True

        # Check the top-left corner and upper white margin (ignoring green felt above top edge).
        x1 = max(0, int(w * 0.18))
        x2 = min(w, max(x1 + 2, int(w * 0.82)))
        y_top_end = min(h, max(10, int((full_card_height or h) * 0.14)))
        header = crop_bgr[:y_top_end, x1:x2]
        if header.size == 0:
            return True
        hsv = cv2.cvtColor(header, cv2.COLOR_BGR2HSV)
        non_felt = ~((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 30))
        if np.count_nonzero(non_felt) < 12:
            y_top_end2 = min(h, max(12, int((full_card_height or h) * 0.24)))
            header = crop_bgr[:y_top_end2, x1:x2]
            hsv = cv2.cvtColor(header, cv2.COLOR_BGR2HSV)
            non_felt = ~((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 30))
            if np.count_nonzero(non_felt) < 12:
                return True
        nf_h = hsv[:, :, 0][non_felt]
        nf_s = hsv[:, :, 1][non_felt]
        nf_v = hsv[:, :, 2][non_felt]
        blue_hdr = float(np.mean((nf_h >= 95) & (nf_h <= 135) & (nf_s >= 65)))
        if blue_hdr > 0.22:
            # Winter court cards (e.g. K♠) have pale blue sky in the center artwork header,
            # while their top-left corner index stays crisp white. Real card backs are blue there too.
            cx1, cx2 = max(0, int(w * 0.04)), min(w, max(2, int(w * 0.22)))
            cy1, cy2 = max(0, int(h * 0.04)), min(h, max(2, int(h * 0.22)))
            tl_crop = crop_bgr[cy1:cy2, cx1:cx2]
            if tl_crop.size > 0:
                tl_hsv = cv2.cvtColor(tl_crop, cv2.COLOR_BGR2HSV)
                tl_blue = float(
                    np.mean((tl_hsv[:, :, 0] >= 95) & (tl_hsv[:, :, 0] <= 135) & (tl_hsv[:, :, 1] >= 65))
                )
                if tl_blue > 0.10 or blue_hdr > 0.42:
                    return True
            elif blue_hdr > 0.42:
                return True
        white_ratio = float(np.mean((nf_s < 55) & (nf_v > 195)))
        if white_ratio > 0.35:
            return False
        return float(np.mean(nf_s)) > self.config.face_down_sat_threshold

    def _ink_mask(self, roi_bgr: np.ndarray) -> np.ndarray:
        """Crisp binary ink mask capturing red/black glyphs while rejecting gray card-border shadows.

        Overlapping Windows 7 Solitaire cards cast a mid-gray rounded top-left border shadow
        (RGB ~135-165) right across the bottom of the covered suit pip. Thresholding at <130
        strips that shadow tail cleanly so Clubs (3-lobe) and Spades (convex dome) stay pure.
        """
        min_ch = np.min(roi_bgr, axis=2)
        return (min_ch < 130).astype(np.uint8) * 255

    def _black_partial_suit_bias(self, suit_glyph: np.ndarray) -> tuple[float, float]:
        """Topological neck/waist check separating overlapped Clubs (concave) from Spades (convex).

        Returns (club_bonus, spade_bonus) in [0.0, 0.06].
        """
        rws = [int(np.count_nonzero(row > 127)) for row in suit_glyph]
        rws = [w for w in rws if w > 0]
        if len(rws) < 8:
            return 0.0, 0.0
        peak_end = max(2, int(len(rws) * 0.58))
        peak_i = int(np.argmax(rws[:peak_end]))
        peak_w = rws[peak_i]
        after = rws[peak_i:]
        if peak_w < 4 or len(after) < 3:
            return 0.0, 0.0
        valley = min(after[: max(1, len(after) - 2)])
        bot_max = max(rws[len(rws) // 2 :])
        neck = valley / float(peak_w)
        jump = bot_max / float(max(1, valley))
        if neck <= 0.78 and jump >= 2.2:
            return 0.06, 0.0
        if neck >= 0.94 and jump <= 1.8:
            return 0.0, 0.06
        return 0.0, 0.0

    def _clean_corner_mask(self, mask: np.ndarray) -> np.ndarray:
        """Removes J/Q/K portrait frame lines, card borders, and right-edge center-pip specks.

        Every vertical border stripe or isolated component hugging the far-right edge
        of the corner crop is discarded so rank and suit templates stay pure.
        """
        mh, mw = mask.shape[:2]
        if mh < 4 or mw < 4:
            return mask
        # Zero out the outermost 1-2px top/left card border edge if it forms a long thin line
        out = mask.copy()
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
        if num_labels <= 1:
            return out

        for lbl in range(1, num_labels):
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            touches_right = (x + cw) >= (mw - 1)
            touches_left = x <= 0
            # Remove tiny noise specks
            if area < 6:
                out[labels == lbl] = 0
                continue
            # Remove thin vertical border/frame lines (e.g. J/Q/K portrait box edge)
            if cw <= max(3, int(mw * 0.14)) and ch >= int(mh * 0.45) and (touches_right or touches_left):
                out[labels == lbl] = 0
                continue
            # Remove disconnected slivers intruding from the center pip / artwork on the far right
            if touches_right and x >= int(mw * 0.78) and cw <= int(mw * 0.24):
                out[labels == lbl] = 0
                continue
            # Remove thin horizontal outer card border lines at the very top or bottom
            if ch <= max(3, int(mh * 0.08)) and cw >= int(mw * 0.55) and (y <= 2 or (y + ch) >= mh - 1):
                out[labels == lbl] = 0
                continue
        return out

    def _clean_single_glyph(self, mask: np.ndarray) -> np.ndarray:
        """Removes stray disconnected slivers inside an isolated rank or suit band."""
        mh, mw = mask.shape[:2]
        if mh < 3 or mw < 3:
            return mask
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels <= 2:
            return mask
        out = mask.copy()
        max_area = max(int(stats[lbl, cv2.CC_STAT_AREA]) for lbl in range(1, num_labels))
        for lbl in range(1, num_labels):
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            touches_right = (x + cw) >= (mw - 1)
            # Keep the two digits of '10' (both large, neither a right-edge border sliver),
            # but drop tiny specks and thin frame fragments touching the right border.
            if area < max(6, int(max_area * 0.12)):
                out[labels == lbl] = 0
            elif touches_right and x >= int(mw * 0.76) and cw <= max(4, int(mw * 0.18)):
                out[labels == lbl] = 0
            elif touches_right and cw <= 3 and ch >= int(mh * 0.6):
                out[labels == lbl] = 0
        return out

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
        """Extracts clean, border-free normalized (rank_glyph, suit_glyph, is_partial_suit)."""
        h, w = card_bgr.shape[:2]
        ref_h = full_card_height if full_card_height and full_card_height > 0 else h
        vis_h = min(h, visible_height) if visible_height and visible_height > 0 else h

        # Align vertically to the card's white interior top edge.
        top_scan = card_bgr[
            : min(vis_h, max(12, int(ref_h * 0.12))),
            int(w * 0.12) : max(int(w * 0.12) + 2, int(w * 0.50)),
        ]
        y_off = 0
        if top_scan.size > 0:
            white_rows = np.where(np.mean(np.min(top_scan, axis=2) > 210, axis=1) > 0.70)[0]
            if white_rows.size > 0:
                y_off = int(white_rows[0])

        # Align horizontally to the card's white interior left edge (skips felt or dark border
        # even if the box is shifted slightly left on sparse/empty-column boards).
        x_off = 0
        left_scan_x2 = min(w, max(8, int(w * 0.20)))
        left_scan_y1 = min(vis_h - 1, y_off + 2)
        left_scan_y2 = min(vis_h, max(left_scan_y1 + 6, y_off + int(ref_h * 0.22)))
        left_scan = card_bgr[left_scan_y1:left_scan_y2, :left_scan_x2]
        if left_scan.size > 0:
            white_cols = np.where(np.mean(np.min(left_scan, axis=2) > 200, axis=0) > 0.65)[0]
            if white_cols.size > 0:
                x_off = int(white_cols[0])

        # Stay strictly left of the J/Q/K artwork frame (~0.20*w) and center pips.
        # Note: '10' in Win7 Solitaire fits comfortably inside x_off + 0.015..0.195 * w.
        x1 = max(0, x_off + int(w * 0.012))
        x2 = min(w, max(x1 + 6, x_off + int(w * 0.192)))
        scan_y2 = min(vis_h, max(y_off + 12, y_off + int(ref_h * 0.30)))
        corner = card_bgr[y_off:scan_y2, x1:x2]
        if corner.size == 0:
            empty = np.zeros((NORM_RANK_SIZE[1], NORM_RANK_SIZE[0]), dtype=np.uint8)
            empty_s = np.zeros((NORM_SUIT_SIZE[1], NORM_SUIT_SIZE[0]), dtype=np.uint8)
            return empty, empty_s, False

        corner_mask = self._clean_corner_mask(self._ink_mask(corner))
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
            rank_mask = self._clean_single_glyph(corner_mask[r_y1:r_y2, :])
            suit_mask = self._clean_single_glyph(corner_mask[s_y1:s_y2, :])
            # Measure actual suit height relative to expected full suit height (~0.105 * ref_h)
            suit_h = s_y2 - s_y1
            expected_suit_h = max(8, int(ref_h * 0.095))
            is_partial_suit = (vis_h < int(ref_h * 0.35)) and (
                s_y2 >= corner_mask.shape[0] - 3 or suit_h < int(expected_suit_h * 0.80)
            )
        else:
            # Fallback to proportional split if bands touch or only one is visible
            split_y = min(corner_mask.shape[0] - 2, max(4, int(ref_h * 0.135)))
            rank_mask = self._clean_single_glyph(corner_mask[:split_y, :])
            suit_mask = self._clean_single_glyph(corner_mask[split_y:, :])
            is_partial_suit = vis_h < int(ref_h * 0.30)

        return (
            self._crop_to_ink_padded(rank_mask, NORM_RANK_SIZE),
            self._crop_to_ink_padded(suit_mask, NORM_SUIT_SIZE),
            is_partial_suit,
        )

    def detect_ink_colour(self, card_bgr: np.ndarray, full_card_height: int | None = None) -> int:
        h, w = card_bgr.shape[:2]
        ref_h = full_card_height if full_card_height and full_card_height > 0 else h
        roi = card_bgr[
            int(ref_h * 0.02) : min(h, max(2, int(ref_h * 0.24))),
            int(w * 0.025) : min(w, max(2, int(w * 0.195))),
        ]
        if roi.size == 0:
            return -1
        b, g, r = cv2.split(roi)
        red_px = int(
            np.count_nonzero((r > 135) & (r.astype(int) - g.astype(int) > 45) & (r.astype(int) - b.astype(int) > 45))
        )
        dark_px = int(np.count_nonzero((r < 85) & (g < 85) & (b < 85)))
        if red_px > dark_px and red_px > 6:
            return 0
        if dark_px > red_px and dark_px > 6:
            return 1
        return -1

    def _match_bank(
        self,
        glyph: np.ndarray,
        bank: dict[int, list[tuple[np.ndarray, np.ndarray]]],
        allowed_keys: tuple[int, ...] | None = None,
    ) -> tuple[int, float]:
        if np.count_nonzero(glyph) < 8 or not bank:
            return -1, 0.0
        packed = self._vec_banks.get(id(bank))
        if packed is not None:
            keys, norm_mat, bin_mat = packed
            if not keys:
                return -1, 0.0
            flat = glyph.astype(np.float32).ravel()
            centered = flat - float(flat.mean())
            denom = float(np.linalg.norm(centered))
            if denom < 1e-5:
                return -1, 0.0
            g_norm = centered / denom
            g_bin = (glyph > 127).ravel()
            corrs = norm_mat @ g_norm
            inter = np.count_nonzero(bin_mat & g_bin, axis=1)
            union = np.count_nonzero(bin_mat | g_bin, axis=1)
            ious = np.divide(inter, union, out=np.zeros_like(corrs), where=union > 0)
            scores = 0.65 * np.maximum(0.0, corrs) + 0.35 * ious
            if allowed_keys is not None:
                best_key = -1
                best_score = -1.0
                for idx, k in enumerate(keys):
                    if k in allowed_keys and scores[idx] > best_score:
                        best_score = float(scores[idx])
                        best_key = k
                return best_key, max(0.0, best_score)
            best_idx = int(np.argmax(scores))
            return keys[best_idx], max(0.0, float(scores[best_idx]))

        g_bin = glyph > 127
        best_key = -1
        best_score = -1.0
        for key, templates in bank.items():
            if allowed_keys is not None and key not in allowed_keys:
                continue
            for tmpl, t_bin in templates:
                res = cv2.matchTemplate(glyph, tmpl, cv2.TM_CCOEFF_NORMED)
                corr = float(np.max(res))
                inter = int(np.count_nonzero(g_bin & t_bin))
                union = int(np.count_nonzero(g_bin | t_bin))
                iou = (inter / union) if union > 0 else 0.0
                score = 0.65 * max(0.0, corr) + 0.35 * iou
                if score > best_score:
                    best_score = score
                    best_key = key
        return best_key, max(0.0, best_score)

    def ocr_rank(self, rank_glyph: np.ndarray) -> int:
        """Runs Tesseract OCR on an upscaled binary rank glyph (single-character mode)."""
        if not self._tesseract_bin or np.count_nonzero(rank_glyph) < 8:
            return -1
        inv = 255 - rank_glyph
        padded = cv2.copyMakeBorder(inv, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
        upscaled = cv2.resize(padded, (0, 0), fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        tmp_path: Path | None = None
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
            txt = proc.stdout.strip().upper().replace(" ", "")
            if txt in OCR_CONFUSION_MAP:
                return OCR_CONFUSION_MAP[txt]
            if len(txt) >= 2 and "0" in txt and "1" in txt:
                return 10
        except Exception:
            pass
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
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

        # Selective OCR when template match is uncertain (< 0.85)
        ocr_r = -1
        if run_ocr_if_uncertain and self.enable_ocr and r_conf < 0.85:
            ocr_r = self.ocr_rank(rank_glyph)
            if ocr_r > 0:
                method_parts.append("ocr")
                if ocr_r == rank:
                    r_conf = min(0.99, r_conf + 0.14)
                elif r_conf < 0.65:
                    rank = ocr_r
                    r_conf = 0.78
                elif {ocr_r, rank} <= {3, 5, 6, 8, 9} and r_conf < 0.83:
                    rank = ocr_r
                    r_conf = 0.80
                else:
                    r_conf = max(0.0, r_conf - 0.18)

        # Suit matching constrained by detected ink colour (never guessed from colour alone!)
        allowed_suits = (HEARTS, DIAMONDS) if colour == 0 else (CLUBS, SPADES) if colour == 1 else None
        suit, s_conf = self._match_bank(suit_glyph, self.suit_templates, allowed_keys=allowed_suits)
        if is_partial_suit:
            if colour == 1:
                c_bias, s_bias = self._black_partial_suit_bias(suit_glyph)
                _, c_top = self._match_bank(suit_glyph, self.suit_top_templates, allowed_keys=(CLUBS,))
                _, s_top = self._match_bank(suit_glyph, self.suit_top_templates, allowed_keys=(SPADES,))
                c_score = c_top + c_bias
                s_score = s_top + s_bias
                if max(c_score, s_score) > s_conf:
                    if c_score >= s_score:
                        suit, s_conf = CLUBS, min(0.99, c_score)
                    else:
                        suit, s_conf = SPADES, min(0.99, s_score)
            else:
                top_suit, top_s_conf = self._match_bank(suit_glyph, self.suit_top_templates, allowed_keys=allowed_suits)
                if top_s_conf > s_conf:
                    suit, s_conf = top_suit, top_s_conf
        else:
            fb_suit, fb_s_conf = self._match_bank(suit_glyph, self.fallback_suit_templates, allowed_keys=allowed_suits)
            if fb_s_conf > s_conf + 0.08:
                suit, s_conf = fb_suit, fb_s_conf

        overall = min(r_conf, s_conf) if (rank > 0 and suit >= 0) else 0.0
        threshold = self.config.card_match_threshold
        if is_partial_suit:
            ok = rank > 0 and suit >= 0 and r_conf >= threshold and s_conf >= 0.62
        else:
            ok = rank > 0 and suit >= 0 and overall >= threshold

        status = "recognized" if ok else "unknown_visible"
        res = RecognitionResult(
            card=Card(suit=suit, rank=rank, face_up=True) if ok else Card.unknown(face_up=True),
            confidence=overall,
            is_empty=False,
            rank_confidence=r_conf,
            suit_confidence=s_conf,
            colour=colour,
            ocr_rank=ocr_r,
            template_rank=rank,
            recognition_method="+".join(method_parts),
            status=status,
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
        """Saves clean, border-free rank/suit templates without overwriting samples."""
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
        if np.count_nonzero(rank_glyph) >= 20:
            cv2.imwrite(str(ranks_dir / f"{rank_label.upper()}{suffix}.png"), rank_glyph)
        if save_suit and not is_partial and np.count_nonzero(suit_glyph) >= 20:
            cv2.imwrite(str(suits_dir / f"{suit_label.upper()}{suffix}.png"), suit_glyph)
        self.load_templates()
