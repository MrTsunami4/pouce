from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from pouce.config import Config
from pouce.gestures import INDEX_TIP, Landmark, get_all_handedness
from pouce.modes.base import BaseMode

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision import HandLandmarkerResult


class ZoomMode(BaseMode):
    label = "Camera Zoom"
    description = "Use two hands: spread apart to zoom in, pinch together to zoom out."

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.hands: list[Sequence[Landmark]] = []
        self.labels: list[str] = []
        self.zoom_level = 1.0
        self.base_distance = 0.0
        self.is_zooming = False

    @property
    def num_hands(self) -> int:
        return 2

    @property
    def window_name(self) -> str:
        return "Camera Zoom"

    @property
    def intro_message(self) -> str:
        return "Use two hands: spread apart to zoom in, pinch together to zoom out."

    def on_result(
        self, result: HandLandmarkerResult, output_image: Any, timestamp_ms: int
    ) -> None:
        self.hands = result.hand_landmarks or []
        self.labels = get_all_handedness(result)

    def process(self, frame: np.ndarray) -> None:
        if len(self.hands) < 2:
            self.is_zooming = False
            return

        hand1, hand2 = self.hands[0], self.hands[1]
        wrist1, wrist2 = hand1[0], hand2[0]
        current_distance = math.hypot(wrist2.x - wrist1.x, wrist2.y - wrist1.y)

        if not self.is_zooming:
            self.base_distance = current_distance
            self.is_zooming = True
        else:
            zoom_delta = current_distance / max(self.base_distance, 1e-6)
            new_zoom = self.zoom_level * zoom_delta
            self.zoom_level = max(
                self.config.zoom_min, min(self.config.zoom_max, new_zoom)
            )
            self.base_distance = current_distance

    def draw(self, frame: np.ndarray) -> None:
        if abs(self.zoom_level - 1.0) > 1e-9:
            self._apply_zoom(frame)
        elif len(self.hands) >= 2:
            self._draw_hands(frame)
        else:
            cv2.putText(
                frame,
                "Show two hands to zoom",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (200, 200, 200),
                2,
            )

        self._draw_zoom_level(frame)

    def _apply_zoom(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        zoom = self.zoom_level

        if zoom >= 1.0:
            new_h = int(h / zoom)
            new_w = int(w / zoom)
            top = (h - new_h) // 2
            left = (w - new_w) // 2
            cropped = frame[top : top + new_h, left : left + new_w]
            zoomed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            new_h = max(1, int(h * zoom))
            new_w = max(1, int(w * zoom))
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            zoomed = np.zeros_like(frame)
            top = (h - new_h) // 2
            left = (w - new_w) // 2
            zoomed[top : top + new_h, left : left + new_w] = resized

        np.copyto(frame, zoomed)

    def _draw_hands(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        for hand in self.hands:
            wrist = hand[0]
            index_tip = hand[INDEX_TIP]
            cv2.circle(
                frame, (int(wrist.x * w), int(wrist.y * h)), 10, (0, 255, 255), -1
            )
            cv2.circle(
                frame,
                (int(index_tip.x * w), int(index_tip.y * h)),
                8,
                (255, 0, 255),
                -1,
            )

    def _draw_zoom_level(self, frame: np.ndarray) -> None:
        cv2.putText(
            frame,
            f"Zoom: {self.zoom_level:.2f}x",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        bar_width, bar_height = 200, 20
        fill_width = max(
            0,
            min(
                bar_width,
                int(
                    (self.zoom_level - self.config.zoom_min)
                    / (self.config.zoom_max - self.config.zoom_min)
                    * bar_width
                ),
            ),
        )

        cv2.rectangle(
            frame, (50, 70), (50 + bar_width, 70 + bar_height), (100, 100, 100), 2
        )
        cv2.rectangle(
            frame, (50, 70), (50 + fill_width, 70 + bar_height), (0, 255, 0), -1
        )
