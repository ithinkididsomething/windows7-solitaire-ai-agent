"""Relative board and card boundary detection for Windows 7 Solitaire.

No hardcoded absolute screen coordinates: locates the green felt playing area
and derives the 7-column Klondike grid proportionally to the detected board size.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from config.settings import PerceptionConfig


@dataclass(frozen=True, slots=True)
class Box:
    """Relative bounding box inside the captured image (x, y, w, h)."""

    x: int
    y: int
    w: int
    h: int

    @property
    def cx(self) -> int:
        return self.x + self.w // 2

    @property
    def cy(self) -> int:
        return self.y + self.h // 2

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h


@dataclass
class DetectedBoard:
    """Geometric layout of all Solitaire regions in image-local coordinates."""

    board_box: Box
    card_width: int
    card_height: int
    stock_box: Box
    waste_box: Box
    foundation_boxes: list[Box]
    tableau_columns: list[Box]
    tableau_cards: list[list[Box]] = field(default_factory=list)
    status_bar_box: Box | None = None
    draw_mode_hint: int | None = None

    def to_screen_point(self, box: Box, origin_x: int, origin_y: int) -> tuple[int, int]:
        return origin_x + box.cx, origin_y + box.cy


def detect_green_felt(image_bgr: np.ndarray, config: PerceptionConfig | None = None) -> Box:
    """Locates the green felt playing surface quickly using a downsampled HSV mask."""
    cfg = config or PerceptionConfig()
    h, w = image_bgr.shape[:2]
    scale = 0.25 if w > 800 else 1.0
    small = cv2.resize(image_bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) if scale < 1.0 else image_bgr
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lower = np.array([cfg.green_felt_hue_range[0], cfg.green_felt_sat_min, cfg.green_felt_val_min])
    upper = np.array([cfg.green_felt_hue_range[1], 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return Box(0, 0, w, max(1, h - 24))

    largest = max(contours, key=cv2.contourArea)
    sx, sy, sbw, sbh = cv2.boundingRect(largest)
    inv = 1.0 / scale
    x, y, bw, bh = int(round(sx * inv)), int(round(sy * inv)), int(round(sbw * inv)), int(round(sbh * inv))
    if bw * bh < 0.25 * w * h:
        return Box(0, 0, w, max(1, h - 24))
    return Box(x, y, min(w - x, bw), min(h - y, bh))


def _find_card_bands(
    image_bgr: np.ndarray,
    col_box: Box,
    card_height: int,
    felt_hsv_mask: np.ndarray,
) -> list[Box]:
    """Segments vertically stacked cards within a single Windows 7 Solitaire tableau column.

    Uses the exact physical geometry of Windows 7 Solitaire stacks:
    1. Locate the first white face-up card top edge (`first_fu_y`).
    2. Infer face-down cards above it at uniform back-offset spacing (~0.068 * card_h).
    3. Infer face-up cards below it from `first_fu_y` to `bottom_y - card_h` at uniform
       face-up offset spacing (~0.221 * card_h).
    """
    h, w = image_bgr.shape[:2]
    x1 = max(0, col_box.x)
    x2 = min(w, col_box.x2)
    y1 = max(0, col_box.y)
    y2 = min(h, col_box.y2)
    if x2 <= x1 or y2 <= y1:
        return []

    col_non_felt = 255 - felt_hsv_mask[y1:y2, x1:x2]
    row_fill = np.mean(col_non_felt > 0, axis=1)
    # Use a low threshold (0.14) when tracking the contiguous column body:
    # green-meadow court cards (e.g. J♦, K♥) drop row_fill to ~0.35 inside their artwork,
    # whereas true empty green felt between column and status bar drops to ~0.00.
    min_block_h = max(10, int(card_height * 0.25))
    n_rows = len(row_fill)
    start_r = -1
    end_r = -1
    r = 0
    while r < n_rows:
        if row_fill[r] > 0.14:
            blk_start = r
            blk_end = r
            gap = 0
            r += 1
            while r < n_rows:
                if row_fill[r] > 0.14:
                    blk_end = r
                    gap = 0
                else:
                    gap += 1
                    if gap > 8:
                        break
                r += 1
            # Skip tiny outline slivers (e.g. 4px bottom lip of top-row Stock/Foundation boxes)
            if blk_end - blk_start >= min_block_h:
                start_r, end_r = blk_start, blk_end
                break
        else:
            r += 1

    if start_r < 0:
        return []

    top_y = y1 + start_r
    bottom_y = y1 + end_r
    total_h = bottom_y - top_y

    # Single card column check — only return early when there's NO blue card back above a white top.
    pad_in = max(4, int((x2 - x1) * 0.12))
    strip = image_bgr[top_y:bottom_y, x1 + pad_in : x2 - pad_in]
    if strip.size == 0:
        return [Box(col_box.x, top_y, col_box.w, max(14, total_h))]

    white_frac = np.mean(np.min(strip, axis=2) > 210, axis=1)
    first_fu_off = -1
    consec = 0
    for r, wf in enumerate(white_frac):
        if wf > 0.65:
            consec += 1
            if consec >= 10:
                first_fu_off = max(0, r - 9)
                break
        else:
            consec = 0

    fd_step = max(10.0, card_height * 0.068)
    fu_step = max(30.0, card_height * 0.221)

    if total_h <= int(card_height * 1.02) and first_fu_off < int(fd_step * 0.7):
        return [Box(col_box.x, top_y, col_box.w, max(14, total_h))]

    card_tops: list[int] = []
    if first_fu_off < 0:
        # All face-down stack
        n_fd = max(1, int(round((total_h - card_height) / fd_step)) + 1)
        for k in range(n_fd):
            card_tops.append(top_y + int(round(k * fd_step)))
    else:
        # Face-down cards above the first face-up card
        n_fd = int(round(first_fu_off / fd_step))
        for k in range(n_fd):
            card_tops.append(top_y + int(round(k * fd_step)))
        first_fu_y = top_y + first_fu_off
        card_tops.append(first_fu_y)

        # Face-up cards below first_fu_y.
        # Windows 7 Solitaire compresses the vertical step when a column grows tall
        # (e.g. 68px -> 65px on an 11-card run). Detect actual flat card-top border lines
        # so tall stacks never drift off by half a card.
        fu_edges: list[int] = []
        gray_col = cv2.cvtColor(image_bgr[:, x1:x2], cv2.COLOR_BGR2GRAY)
        mid_x1 = int((x2 - x1) * 0.25)
        mid_x2 = max(mid_x1 + 8, int((x2 - x1) * 0.88))
        mid = gray_col[:, mid_x1:mid_x2]
        if mid.size > 0:
            row_mean = np.mean(mid, axis=1)
            row_std = np.std(mid, axis=1)
            y_scan = first_fu_y + max(18, int(card_height * 0.14))
            y_scan_end = min(h - 6, bottom_y - int(card_height * 0.80))
            min_step = max(18, int(card_height * 0.14))
            while y_scan < y_scan_end:
                below = float(np.mean(row_mean[y_scan + 2 : y_scan + 5]))
                below_std = float(np.mean(row_std[y_scan + 2 : y_scan + 5]))
                if below > 228.0 and below_std < 18.0 and (below - float(row_mean[y_scan])) > 20.0 and float(row_std[y_scan]) < 35.0:
                    best_y = y_scan
                    best_s = below - float(row_mean[y_scan])
                    for k in range(1, 8):
                        yy = y_scan + k
                        if yy + 5 >= len(row_mean):
                            break
                        b2 = float(np.mean(row_mean[yy + 2 : yy + 5]))
                        bs2 = float(np.mean(row_std[yy + 2 : yy + 5]))
                        s2 = b2 - float(row_mean[yy])
                        if b2 > 228.0 and bs2 < 18.0 and s2 > best_s and float(row_std[yy]) < 35.0:
                            best_y, best_s = yy, s2
                    fu_edges.append(best_y)
                    y_scan = best_y + min_step
                else:
                    y_scan += 1

        if fu_edges:
            card_tops.extend(fu_edges)
        else:
            fu_span = max(0, (bottom_y - card_height) - first_fu_y)
            n_extra_fu = int(round(fu_span / fu_step)) if fu_span > int(fu_step * 0.45) else 0
            for k in range(1, n_extra_fu + 1):
                card_tops.append(first_fu_y + int(round(k * fu_step)))

    boxes: list[Box] = []
    for i, cy_top in enumerate(card_tops):
        if i + 1 < len(card_tops):
            ch = min(card_height, card_tops[i + 1] - cy_top + 4)
        else:
            ch = min(card_height, bottom_y - cy_top)
        boxes.append(Box(col_box.x, cy_top, col_box.w, max(14, ch)))
    return boxes


def _detect_columns_from_mask(
    non_felt: np.ndarray,
    board: Box,
) -> tuple[list[tuple[int, int]], int, int] | None:
    """Finds actual card column x-ranges from vertical non-felt projection.

    Returns (col_spans, top_y, card_height) if exactly 7 columns are cleanly detected.
    """
    h, w = non_felt.shape[:2]
    # Ignore the very bottom status bar area if present
    search_h = min(h, board.y2)
    tab_region = non_felt[int(board.y + board.h * 0.25) : search_h, board.x : board.x2]
    if tab_region.size == 0:
        return None

    col_fill = np.mean(tab_region > 0, axis=0)
    active = col_fill > 0.08
    spans: list[tuple[int, int]] = []
    in_span = False
    start = 0
    for i, val in enumerate(active):
        if val and not in_span:
            in_span = True
            start = i
        elif not val and in_span:
            in_span = False
            if i - start >= max(25, int(board.w * 0.05)):
                spans.append((board.x + start, board.x + i))
    if in_span and len(active) - start >= max(25, int(board.w * 0.05)):
        spans.append((board.x + start, board.x + len(active)))

    if len(spans) != 7:
        return None

    widths = [x2 - x1 for x1, x2 in spans]
    card_w = int(np.median(widths))
    card_h = int(round(card_w * 1.36))

    # Detect top row Y from the upper 28% of the board
    upper_strip = non_felt[board.y : int(board.y + board.h * 0.28), board.x : board.x2]
    row_fill = np.mean(upper_strip > 0, axis=1)
    active_rows = np.where(row_fill > 0.12)[0]
    if active_rows.size > 20:
        top_y = board.y + int(active_rows[0])
        bottom_top_y = board.y + int(active_rows[-1])
        measured_h = bottom_top_y - top_y
        if int(card_w * 1.15) <= measured_h <= int(card_w * 1.65):
            card_h = measured_h
    else:
        top_y = board.y + int(board.h * 0.045)

    return spans, top_y, card_h


def _snap_box_x(
    box: Box,
    non_felt: np.ndarray,
    board: Box,
    expected_w: int,
    expected_h: int,
) -> Box | None:
    """Snaps a card box horizontally to its actual contiguous non-felt card edges."""
    h, w = non_felt.shape[:2]
    pad = max(12, int(expected_w * 0.22))
    sx1 = max(board.x, box.x - pad)
    sx2 = min(board.x2, box.x2 + pad)
    sy1 = max(0, box.y + max(4, int(expected_h * 0.08)))
    sy2 = min(h, box.y + max(16, int(expected_h * 0.85)))
    if sx2 <= sx1 or sy2 <= sy1:
        return None
    strip = non_felt[sy1:sy2, sx1:sx2]
    col_fill = np.mean(strip > 0, axis=0)
    active = col_fill > 0.55
    # Find the contiguous run containing (or closest to) box.cx
    target = box.cx - sx1
    runs: list[tuple[int, int]] = []
    in_r = False
    rs = 0
    for i, v in enumerate(active):
        if v and not in_r:
            in_r = True
            rs = i
        elif not v and in_r:
            in_r = False
            runs.append((rs, i))
    if in_r:
        runs.append((rs, len(active)))
    if not runs:
        return None
    # Prefer a run that encloses target and matches expected card width.
    min_w = int(expected_w * 0.78)
    max_w = int(expected_w * 1.22)
    best: tuple[int, int] | None = None
    best_dist = 10**9
    for r1, r2 in runs:
        rw = r2 - r1
        if not (min_w <= rw <= max_w):
            continue
        dist = 0 if r1 <= target <= r2 else min(abs(target - r1), abs(target - r2))
        if dist < best_dist:
            best_dist = dist
            best = (r1, r2)
    if best is None:
        return None
    return Box(sx1 + best[0], box.y, best[1] - best[0], box.h)


def detect_board(image_bgr: np.ndarray, config: PerceptionConfig | None = None) -> DetectedBoard:
    """Detects the full Klondike board layout from a Solitaire client screenshot."""
    cfg = config or PerceptionConfig()
    board = detect_green_felt(image_bgr, cfg)

    # Build felt mask first so we can detect exact column bounds when available.
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array([cfg.green_felt_hue_range[0], cfg.green_felt_sat_min, cfg.green_felt_val_min])
    upper = np.array([cfg.green_felt_hue_range[1], 255, 255])
    felt_mask = cv2.inRange(hsv, lower, upper)
    non_felt = 255 - felt_mask

    detected = _detect_columns_from_mask(non_felt, board)
    if detected is not None:
        spans, top_y, card_h = detected
        col_xs = [s[0] for s in spans]
        card_w = int(np.median([s[1] - s[0] for s in spans]))
        # Guard against clipped top-row outlines slightly under-estimating card_h
        card_h = max(card_h, int(round(card_w * 1.40)))
        # Detect tableau start Y cleanly from lower region (skip 14px past top-row bottom border)
        tab_search_y = min(image_bgr.shape[0] - 1, top_y + card_h + 14)
        tab_strip = non_felt[tab_search_y : board.y2, board.x : board.x2]
        t_rows = np.where(np.mean(tab_strip > 0, axis=1) > 0.12)[0]
        if t_rows.size > 10:
            tab_y = tab_search_y + int(t_rows[0])
        else:
            tab_y = top_y + card_h + int(board.h * 0.055)
    else:
        # Exact proportional 7-column Windows 7 Solitaire layout (works even when columns are empty!)
        card_w = int(round(board.w * 0.0824))
        card_h = int(round(card_w * 1.45))
        col_step = board.w * 0.1252
        start_x = board.x + int(round(board.w * 0.0836))
        top_y = board.y + int(round(board.h * 0.040))
        tab_y = board.y + int(round(board.h * 0.300))
        col_xs = [start_x + int(round(i * col_step)) for i in range(7)]

        # Snap occupied top/tableau slots to their real card edges so empty columns never cause drift.
        snapped_widths: list[int] = []
        snapped_col_xs: dict[int, int] = {}
        # Check foundations (cols 3..6) and stock (col 0) and tableau (cols 0..6)
        probe_list: list[tuple[int, Box]] = [(0, Box(col_xs[0], top_y, card_w, card_h))]
        for i in range(4):
            probe_list.append((3 + i, Box(col_xs[3 + i], top_y, card_w, card_h)))
        for i in range(7):
            probe_list.append((i, Box(col_xs[i], tab_y, card_w, card_h)))
        for col_idx, probe in probe_list:
            snapped = _snap_box_x(probe, non_felt, board, card_w, card_h)
            if snapped is not None:
                snapped_widths.append(snapped.w)
                snapped_col_xs.setdefault(col_idx, snapped.x)
        if snapped_widths:
            card_w = int(np.median(snapped_widths))
            card_h = max(card_h, int(round(card_w * 1.38)))
        for col_idx, sx in snapped_col_xs.items():
            col_xs[col_idx] = sx

    tab_h = max(card_h, board.y2 - tab_y - int(board.h * 0.02))

    stock_box = Box(col_xs[0], top_y, card_w, card_h)
    waste_box = Box(col_xs[1], top_y, card_w, card_h)
    foundation_boxes = [Box(col_xs[3 + i], top_y, card_w, card_h) for i in range(4)]
    tableau_columns = [Box(col_xs[i], tab_y, card_w, tab_h) for i in range(7)]

    tableau_cards = [
        _find_card_bands(image_bgr, col_box, card_h, felt_mask)
        for col_box in tableau_columns
    ]

    status_bar_box = Box(board.x, board.y2, board.w, max(0, image_bgr.shape[0] - board.y2))

    # Detect draw-three fan in waste area using bright white card pixels and align
    # `waste_box` tightly to the RIGHTMOST exposed (playable) card.
    waste_check_x2 = min(image_bgr.shape[1], col_xs[3] - 10)
    w_strip_bgr = image_bgr[top_y + 10 : top_y + max(12, card_h - 10), col_xs[1] : waste_check_x2]
    white_col = (
        np.mean(np.min(w_strip_bgr, axis=2) > 200, axis=0)
        if w_strip_bgr.size > 0
        else np.array([])
    )
    active_cols = np.where(white_col > 0.45)[0]
    draw_hint = None
    if active_cols.size > 0:
        waste_right_x = col_xs[1] + int(active_cols[-1])
        # Snap right edge cleanly out to the card's non-felt outer border (avoids 2-5px inset)
        nf_slice = non_felt[top_y + 10 : top_y + max(12, card_h - 10), waste_right_x : waste_check_x2]
        if nf_slice.size > 0:
            nf_cols = np.mean(nf_slice > 0, axis=0)
            for off, val in enumerate(nf_cols):
                if val > 0.55:
                    waste_right_x = min(waste_check_x2, waste_right_x + 1)
                else:
                    break
        waste_span_w = waste_right_x - col_xs[1]
        if waste_span_w > int(card_w * 1.15):
            draw_hint = 3
            waste_box = Box(max(col_xs[1], waste_right_x - card_w), top_y, card_w, card_h)
        elif waste_span_w > int(card_w * 0.70):
            waste_box = Box(max(col_xs[1], waste_right_x - card_w), top_y, card_w, card_h)

    return DetectedBoard(
        board_box=board,
        card_width=card_w,
        card_height=card_h,
        stock_box=stock_box,
        waste_box=waste_box,
        foundation_boxes=foundation_boxes,
        tableau_columns=tableau_columns,
        tableau_cards=tableau_cards,
        status_bar_box=status_bar_box,
        draw_mode_hint=draw_hint,
    )
