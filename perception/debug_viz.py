"""Debug visualization overlay for card recognition diagnostics."""

from __future__ import annotations

import cv2
import numpy as np

from perception.board_detection import Box, DetectedBoard
from perception.card_recognition import RecognitionResult

# BGR colors for visual status indicators
COLOR_RECOGNIZED = (16, 185, 129)     # green
COLOR_MEDIUM = (11, 158, 245)         # amber/orange
COLOR_UNKNOWN_VIS = (68, 68, 239)     # red
COLOR_FACE_DOWN = (235, 130, 50)      # blue
COLOR_EMPTY = (120, 120, 120)         # gray


def draw_recognition_debug(
    image_bgr: np.ndarray,
    board: DetectedBoard,
    annotations: list[tuple[Box, RecognitionResult]],
) -> np.ndarray:
    """Renders bounding boxes and confidence labels for every inspected card region."""
    out = image_bgr.copy()
    for box, res in annotations:
        if res.status == "recognized":
            color = COLOR_RECOGNIZED if res.confidence >= 0.85 else COLOR_MEDIUM
            label = f"{res.card.ascii_str()} {int(res.confidence * 100)}%"
        elif res.status == "face_down":
            color = COLOR_FACE_DOWN
            label = "BACK"
        elif res.status == "unknown_visible":
            color = COLOR_UNKNOWN_VIS
            label = f"UNK {int(res.confidence * 100)}%"
        else:
            continue

        cv2.rectangle(out, (box.x, box.y), (box.x2, box.y2), color, 2)
        ty = max(18, box.y + 18)
        cv2.putText(
            out,
            label,
            (box.x + 4, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            label,
            (box.x + 4, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )
    return out
