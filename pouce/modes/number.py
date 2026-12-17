from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from pouce.config import Config
from pouce.gestures import (
    FINGER_TIPS,
    Landmark,
    count_fingers,
    get_all_handedness,
)
from pouce.modes.base import BaseMode

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision import HandLandmarkerResult


class NumberMode(BaseMode):
    label = "Finger Count"
    description = "Count fingers on one or two hands."

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.multi_hand_counts: list[tuple[str, int]] = []
        self.multi_hand_landmarks: list[Sequence[Landmark]] = []

    @property
    def num_hands(self) -> int:
        return 2

    @property
    def window_name(self) -> str:
        return "Finger Count"

    @property
    def intro_message(self) -> str:
        return "System Ready. Show fingers to display a number!"

    def on_result(
        self, result: HandLandmarkerResult, output_image: Any, timestamp_ms: int
    ) -> None:
        hands = result.hand_landmarks or []
        labels = get_all_handedness(result)

        self.multi_hand_counts = [
            (
                labels[idx] if idx < len(labels) else f"Hand {idx + 1}",
                count_fingers(hand, self.config),
            )
            for idx, hand in enumerate(hands)
        ]
        self.multi_hand_landmarks = hands

    def process(self, frame: np.ndarray) -> None:
        pass

    def draw(self, frame: np.ndarray) -> None:
        self._draw_finger_count(frame)
        self._draw_finger_tips(frame)
        self._draw_palms(frame)

    def _draw_finger_count(self, frame: np.ndarray) -> None:
        if not self.multi_hand_counts:
            cv2.putText(
                frame,
                "No hand detected",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )
            return

        y = 50
        for label, count in self.multi_hand_counts:
            cv2.putText(
                frame,
                f"{label}: {count}",
                (30, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2,
            )
            y += 40

    def _draw_finger_tips(self, frame: np.ndarray) -> None:
        if not self.multi_hand_landmarks:
            return

        h, w = frame.shape[:2]
        for hand in self.multi_hand_landmarks:
            for idx in FINGER_TIPS:
                lm = hand[idx]
                x, y = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (x, y), 6, (255, 0, 255), -1)
                cv2.putText(
                    frame,
                    str(idx),
                    (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 255),
                    2,
                )

    def _draw_palms(self, frame: np.ndarray) -> None:
        if not self.multi_hand_landmarks:
            return

        h, w = frame.shape[:2]
        for hand in self.multi_hand_landmarks:
            wrist = hand[0]
            index_mcp = hand[5]
            pinky_mcp = hand[17]
            palm_cx = (wrist.x + index_mcp.x + pinky_mcp.x) / 3.0
            palm_cy = (wrist.y + index_mcp.y + pinky_mcp.y) / 3.0
            x, y = int(palm_cx * w), int(palm_cy * h)
            cv2.circle(frame, (x, y), 8, (0, 165, 255), -1)
            cv2.putText(
                frame,
                "palm",
                (x + 10, y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                2,
            )
