from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from pouce.config import Config
from pouce.gestures import (
    INDEX_TIP,
    THUMB_TIP,
    Landmark,
    calculate_pinch_distance,
    get_first_hand,
)
from pouce.modes.base import BaseMode

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision import HandLandmarkerResult


class BallMode(BaseMode):
    label = "Energy Ball & Screenshot"
    description = (
        "Pinch thumb and index to create an energy ball. "
        "A screenshot is saved when you pinch."
    )
    web_warning = (
        "Screenshots are saved on the server running the app, not on your machine."
    )

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.landmarks: Sequence[Landmark] | None = None
        self.distance: float = 0.0
        self.was_pinching: bool = False

    @property
    def num_hands(self) -> int:
        return 1

    @property
    def window_name(self) -> str:
        return "Gesture Controller"

    @property
    def intro_message(self) -> str:
        return "System Ready. Pinch your fingers to take a screenshot!"

    def on_result(
        self, result: HandLandmarkerResult, output_image: Any, timestamp_ms: int
    ) -> None:
        hand = get_first_hand(result)
        if hand:
            self.landmarks = hand
            self.distance = calculate_pinch_distance(hand)
        else:
            self.landmarks = None
            self.distance = 0.0

    def process(self, frame: np.ndarray) -> None:
        is_pinching = (
            self.distance < self.config.pinch_threshold and self.landmarks is not None
        )

        if is_pinching and not self.was_pinching:
            filename = f"screenshot_{int(time.time() * 1000)}.png"
            cv2.imwrite(filename, frame)
            print(f"Screenshot saved: {filename}")

        self.was_pinching = is_pinching

    def draw(self, frame: np.ndarray) -> None:
        if not self.landmarks:
            return

        h, w = frame.shape[:2]
        thumb = self.landmarks[THUMB_TIP]
        index = self.landmarks[INDEX_TIP]

        thumb_px = (int(thumb.x * w), int(thumb.y * h))
        index_px = (int(index.x * w), int(index.y * h))
        center = ((thumb_px[0] + index_px[0]) // 2, (thumb_px[1] + index_px[1]) // 2)
        radius = int(self.distance * self.config.radius_scale)

        if self.distance < self.config.pinch_threshold:
            cv2.circle(frame, center, radius, (0, 255, 0), -1)
            cv2.putText(
                frame,
                "PINCH ACTIVE",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
        else:
            cv2.line(frame, thumb_px, index_px, (200, 200, 200), 2)
            cv2.circle(frame, center, radius, (255, 255, 0), 3)

        cv2.putText(
            frame,
            f"Dist: {self.distance:.3f}",
            (center[0] - 40, center[1] + radius + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
        )
