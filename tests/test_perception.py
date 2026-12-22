"""Unit tests for synthetic board detection and state reconstruction."""

import numpy as np

from perception.board_detection import detect_board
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
    rec = CardRecognizer(templates_dir=__import__("pathlib").Path("__nonexistent__"))
    reconstructor = StateReconstructor(recognizer=rec)
    res = reconstructor.reconstruct(img, origin_x=100, origin_y=50)
    assert res.board.stock_box.w > 0
    assert len(res.warnings) >= 1
    sx, sy = res.card_screen_center("stock", 0)
    assert sx > 100 and sy > 50
