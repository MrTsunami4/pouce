from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from pouce.config import Config
from pouce.gestures import (
    INDEX_TIP,
    Landmark,
    calculate_pinch_distance,
    count_fingers,
    get_first_hand,
)
from pouce.modes.base import BaseMode

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision import HandLandmarkerResult


class PaintMode(BaseMode):
    label = "Air Painter"
    description = (
        "Pinch to draw. Hold all 5 fingers for half a second to clear the canvas."
    )

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.landmarks: Sequence[Landmark] | None = None
        self.distance: float = 0.0
        self.finger_count: int = 0
        self.canvas: np.ndarray | None = None
        self.prev_brush_pos: tuple[int, int] | None = None
        self.clear_start: float | None = None

    @property
    def num_hands(self) -> int:
        return 1

    @property
    def window_name(self) -> str:
        return "Air Painter"

    @property
    def intro_message(self) -> str:
        return "System Ready. Pinch to draw, hold 5 fingers to clear!"

    def on_result(
        self, result: HandLandmarkerResult, output_image: Any, timestamp_ms: int
    ) -> None:
        hand = get_first_hand(result)
        if hand:
            self.landmarks = hand
            self.distance = calculate_pinch_distance(hand)
            self.finger_count = count_fingers(hand, self.config)
        else:
            self.landmarks = None
            self.distance = 0.0
            self.finger_count = 0
            self.prev_brush_pos = None
            self.clear_start = None

    def process(self, frame: np.ndarray) -> None:
        if self.canvas is None:
            self.canvas = np.zeros_like(frame)

        if not self.landmarks:
            self.prev_brush_pos = None
            self.clear_start = None
            return

        h, w = frame.shape[:2]
        index = self.landmarks[INDEX_TIP]
        ix, iy = int(index.x * w), int(index.y * h)

        if self.distance < self.config.pinch_threshold:
            if self.prev_brush_pos is not None:
                cv2.line(
                    self.canvas,
                    self.prev_brush_pos,
                    (ix, iy),
                    self.config.brush_color,
                    self.config.brush_thickness,
                )
            self.prev_brush_pos = (ix, iy)
        else:
            self.prev_brush_pos = None

        if self.finger_count >= 5:
            if self.clear_start is None:
                self.clear_start = time.time()
            elif time.time() - self.clear_start >= self.config.clear_hold_seconds:
                self.canvas = np.zeros_like(frame)
                self.clear_start = None
        else:
            self.clear_start = None

    def draw(self, frame: np.ndarray) -> None:
        self._draw_canvas(frame)
        self._draw_brush(frame)
        if self.clear_start is not None:
            cv2.putText(
                frame,
                "Hold 5 fingers to clear",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

    def _draw_canvas(self, frame: np.ndarray) -> None:
        if self.canvas is None:
            return

        canvas_gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(canvas_gray, 10, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)
        img_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        img_fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
        np.copyto(frame, cv2.add(img_bg, img_fg))

    def _draw_brush(self, frame: np.ndarray) -> None:
        if not self.landmarks:
            return

        h, w = frame.shape[:2]
        index = self.landmarks[INDEX_TIP]
        ix, iy = int(index.x * w), int(index.y * h)
        color = self.config.brush_color
        thickness = self.config.brush_thickness
        radius = -1 if self.distance < self.config.pinch_threshold else thickness

        cv2.circle(frame, (ix, iy), thickness, color, radius)
        cv2.putText(
            frame, "Brush", (ix + 10, iy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
        )
