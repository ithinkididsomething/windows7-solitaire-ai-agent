"""Unit tests for synthetic board detection and state reconstruction."""

from pathlib import Path

import cv2
import numpy as np

from engine.card import CLUBS, DIAMONDS, HEARTS, SPADES, Card
from engine.game_state import GameState
from execution.move_verifier import verify_move
from perception.board_detection import Box, _find_card_bands, detect_board
from perception.card_recognition import CardRecognizer
from perception.state_reconstruction import StateReconstructor


def _synthetic_board_image(width: int = 800, height: int = 600) -> np.ndarray:
    """Creates a green felt board image with a few white face-up and blue face-down cards."""
    # Green felt in BGR (OpenCV HSV green hue ~60)
    img = np.full((height, width, 3), (38, 118, 28), dtype=np.uint8)
    # Draw a stock card back (blue) at approximate column 0 top
    img[30:150, 30:115] = (170, 80, 20)
    # Draw a white face-up card at tableau column 0
    img[190:310, 30:115] = (245, 245, 245)
    # Red top-left corner pip
    img[200:218, 40:55] = (20, 20, 210)
    return img


def test_detect_board_relative_geometry():
    img = _synthetic_board_image(800, 600)
    board = detect_board(img)
    assert len(board.foundation_boxes) == 4
    assert len(board.tableau_columns) == 7
    assert board.card_width > 50
    assert board.card_height > board.card_width
    assert board.stock_box.x < board.waste_box.x < board.foundation_boxes[0].x


def test_reconstructor_marks_unknown_without_templates():
    img = _synthetic_board_image(800, 600)
    rec = CardRecognizer(templates_dir=Path("__nonexistent__"))
    reconstructor = StateReconstructor(recognizer=rec)
    res = reconstructor.reconstruct(img, origin_x=100, origin_y=50)
    assert res.board.stock_box.w > 0
    assert len(res.warnings) >= 1
    sx, sy = res.card_screen_center("stock", 0)
    assert sx > 100 and sy > 50


def test_stock_card_back_is_face_down_and_winter_king_is_face_up():
    rec = CardRecognizer(enable_ocr=False)
    # Blue card back with blue density across both interior and top-left corner
    back = np.full((240, 165, 3), (185, 110, 55), dtype=np.uint8)
    assert rec.is_face_down(back, full_card_height=240) is True

    # Face-up winter court card (white frame + crisp white top-left corner + ~28% blue sky header)
    king = np.full((240, 165, 3), (248, 248, 248), dtype=np.uint8)
    king[22:190, 36:152] = (225, 185, 125)  # sky artwork starts below top white margin (~28% of header)
    king[14:38, 10:26] = (20, 20, 20)  # black corner rank ink
    assert rec.is_face_down(king, full_card_height=240) is False


def test_extract_corner_crops_aligns_left_edge_and_strips_portrait_frame():
    rec = CardRecognizer(enable_ocr=False)
    # Build a synthetic card shifted right by 10px (green felt + dark left border on the left)
    card = np.full((240, 175, 3), (38, 118, 28), dtype=np.uint8)
    card[8:236, 10:172] = (248, 248, 248)
    card[8:236, 10:12] = (60, 60, 60)  # dark left outer card border
    # Portrait frame line right at x ~ 0.21*w past the corner index
    card[16:220, 46:49] = (50, 50, 50)
    # Crisp rank & suit glyphs cleanly inside left corner index
    card[20:42, 18:32] = (15, 15, 15)
    card[48:66, 18:32] = (15, 15, 15)
    rg, sg, is_partial = rec.extract_corner_crops(card, full_card_height=240, visible_height=240)
    assert is_partial is False
    assert np.count_nonzero(rg) > 120
    assert np.count_nonzero(sg) > 120
    # Left border stripe must NOT leak into normalized rank glyph's leftmost column
    assert int(np.count_nonzero(rg[:, 0])) < 10


def test_green_meadow_artwork_does_not_truncate_tableau_column():
    # Regression test for Win7 J♦ / K♥ cards whose interior green painting matches felt HSV.
    img = np.full((900, 300, 3), (38, 118, 28), dtype=np.uint8)
    # Stacked column x=50..260 (w=210), y=100..580 (total_h=480, card_h=306)
    img[100:580, 50:260] = (248, 248, 248)
    # Insert a large green meadow inside the bottom court card (rows 420..500, 65% width)
    img[420:500, 82:218] = (45, 145, 40)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    felt_mask = cv2.inRange(hsv, np.array([35, 35, 30]), np.array([95, 255, 255]))
    boxes = _find_card_bands(img, Box(50, 100, 210, 750), card_height=306, felt_hsv_mask=felt_mask)
    assert len(boxes) >= 2
    assert boxes[-1].y2 >= 565


def test_top_row_outline_sliver_does_not_hide_tableau_column():
    # Regression test for freshly dealt boards where a 4px bottom lip of an empty
    # Foundation/Stock outline sits at the top of the tableau search region.
    img = np.full((900, 300, 3), (38, 118, 28), dtype=np.uint8)
    # 4px grey bottom border sliver from top-row card box at y=100..104
    img[100:104, 50:260] = (180, 180, 180)
    # Actual tableau card starts 60px lower
    img[164:464, 50:260] = (248, 248, 248)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    felt_mask = cv2.inRange(hsv, np.array([35, 35, 30]), np.array([95, 255, 255]))
    boxes = _find_card_bands(img, Box(50, 100, 210, 750), card_height=290, felt_hsv_mask=felt_mask)
    assert len(boxes) == 1
    assert boxes[0].y >= 160 and boxes[0].h >= 280


def test_verify_move_allows_draw3_waste_underneath():
    expected = GameState(
        stock=tuple(Card.unknown(face_up=False) for _ in range(15)),
        waste=(),
        foundations=((Card(CLUBS, 1),), (), (), ()),
        tableau=((), (), (), (Card(HEARTS, 5), Card(SPADES, 4)), (), (), ()),
        draw_mode=3,
    )
    observed = GameState(
        stock=tuple(Card.unknown(face_up=False) for _ in range(15)),
        waste=(Card(DIAMONDS, 11),),
        foundations=((Card(CLUBS, 1),), (), (), ()),
        tableau=((), (), (), (Card(HEARTS, 5), Card(SPADES, 4)), (), (), ()),
        draw_mode=3,
    )
    before = np.zeros((40, 40, 3), dtype=np.uint8)
    after = np.full((40, 40, 3), 255, dtype=np.uint8)
    ver = verify_move(expected, observed, before, after)
    assert ver.verified is True


def test_template_bank_covers_all_13_ranks_and_4_suits():
    rec = CardRecognizer(enable_ocr=False)
    assert set(rec.rank_templates.keys()) == set(range(1, 14))
    assert set(rec.suit_templates.keys()) == {HEARTS, DIAMONDS, CLUBS, SPADES}
    assert set(rec.suit_top_templates.keys()) == {HEARTS, DIAMONDS, CLUBS, SPADES}


def test_loads_all_52_card_reference_assets():
    rec = CardRecognizer(enable_ocr=False)
    assert rec.loaded_card_reference_count == 52
    assert set(rec.card_references.keys()) == set(range(52))


def test_black_partial_suit_bias_separates_club_and_spade():
    rec = CardRecognizer(enable_ocr=False)
    # Build synthetic concave 3-lobe club top (narrow neck, wide shoulders)
    club = np.zeros((28, 28), dtype=np.uint8)
    club[2:12, 8:20] = 255    # top lobe (w=12)
    club[12:17, 10:18] = 255  # pinched neck (w=8, neck=0.67)
    club[17:26, 2:26] = 255   # wide side lobes (w=24, jump=3.0)
    cb, sb = rec._black_partial_suit_bias(club)
    assert cb > 0 and sb == 0.0

    # Build synthetic convex spade dome (monotonically widening)
    spade = np.zeros((28, 28), dtype=np.uint8)
    for y in range(2, 26):
        hw = 2 + (y - 2) // 2
        spade[y, 14 - hw : 14 + hw] = 255
    cb2, sb2 = rec._black_partial_suit_bias(spade)
    assert sb2 > 0 and cb2 == 0.0


def test_real_captured_boards_zero_warnings_if_present():
    caps = [
        Path("captures/queen_bug_now.png"),
        Path("captures/audit_now.png"),
        Path("captures/live2_mismatch_13.png"),
        Path("captures/latest.png"),
        Path("captures/live_printwindow.png"),
        Path("captures/nonmax_1600.png"),
    ]
    existing = [p for p in caps if p.exists()]
    if not existing:
        return
    recon = StateReconstructor()
    for p in existing:
        img = cv2.imread(str(p))
        res = recon.reconstruct(img, draw_mode=3, fast_mode=True)
        assert res.warnings == [], f"{p.name}: {res.warnings}"
        assert res.avg_confidence >= 0.90
        if p.name == "queen_bug_now.png":
            assert res.state.tableau[0][0].ascii_str() == "KC"
            assert res.state.tableau[3][3].ascii_str() == "QC"
            assert res.state.tableau[6][1].ascii_str() == "KS"
