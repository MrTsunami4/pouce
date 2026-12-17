from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from pouce.config import Config
from pouce.gestures import (
    INDEX_TIP,
    Landmark,
    calculate_pinch_distance,
    get_all_handedness,
)
from pouce.modes.base import BaseMode

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision import HandLandmarkerResult

try:
    import pyautogui

    PYAUTOGUI_AVAILABLE = True
except Exception:
    PYAUTOGUI_AVAILABLE = False


class MouseMode(BaseMode):
    label = "Virtual Mouse"
    description = "Move hand to control cursor. Pinch to click. Two hands for drag."
    web_enabled = False

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.landmarks: Sequence[Landmark] | None = None
        self.landmarks_right: Sequence[Landmark] | None = None
        self.distance: float = 0.0
        self.is_pinching = False
        self.was_pinching = False
        self.is_dragging = False

        if PYAUTOGUI_AVAILABLE:
            self.screen_width, self.screen_height = pyautogui.size()
        else:
            self.screen_width, self.screen_height = 1920, 1080

        self.sensitivity = config.mouse_sensitivity
        self.prev_cursor_pos: tuple[int, int] | None = None

    @property
    def num_hands(self) -> int:
        return 2

    @property
    def window_name(self) -> str:
        return "Virtual Mouse"

    @property
    def intro_message(self) -> str:
        return "Move hand to control cursor. Pinch to click. Two hands = drag."

    def on_result(
        self, result: HandLandmarkerResult, output_image: Any, timestamp_ms: int
    ) -> None:
        hands = result.hand_landmarks or []
        labels = get_all_handedness(result)

        self.landmarks = None
        self.landmarks_right = None

        for idx, hand in enumerate(hands):
            label = labels[idx] if idx < len(labels) else ""
            if label == "Left":
                self.landmarks = hand
            elif label == "Right":
                self.landmarks_right = hand

        if not self.landmarks:
            self.landmarks = hands[0] if hands else None

        if self.landmarks:
            self.distance = calculate_pinch_distance(self.landmarks)
            self.is_pinching = self.distance < self.config.pinch_threshold
        else:
            self.distance = 0.0
            self.is_pinching = False

    def process(self, frame: np.ndarray) -> None:
        if not PYAUTOGUI_AVAILABLE or not self.landmarks:
            return

        index = self.landmarks[INDEX_TIP]
        screen_x = int(index.x * self.screen_width)
        screen_y = int(index.y * self.screen_height)

        if self.prev_cursor_pos:
            dx = (screen_x - self.prev_cursor_pos[0]) * self.sensitivity
            dy = (screen_y - self.prev_cursor_pos[1]) * self.sensitivity
            current_pos = pyautogui.position()
            new_x = max(0, min(self.screen_width - 1, current_pos.x + dx))
            new_y = max(0, min(self.screen_height - 1, current_pos.y + dy))
            pyautogui.moveTo(int(new_x), int(new_y))

        self.prev_cursor_pos = (screen_x, screen_y)

        if self.is_pinching and not self.was_pinching:
            if self.landmarks_right and not self.is_dragging:
                self.is_dragging = True
                pyautogui.mouseDown()
            else:
                pyautogui.click()
        elif not self.is_pinching and self.was_pinching:
            if self.is_dragging:
                pyautogui.mouseUp()
                self.is_dragging = False

        self.was_pinching = self.is_pinching

    def draw(self, frame: np.ndarray) -> None:
        if not self.landmarks:
            if not PYAUTOGUI_AVAILABLE:
                cv2.putText(
                    frame,
                    "pyautogui not available",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "Show hand to control cursor",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (200, 200, 200),
                    2,
                )
            return

        self._draw_cursor(frame)
        self._draw_click_state(frame)
        if self.landmarks_right:
            self._draw_drag_indicator(frame)

    def _draw_cursor(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        index = self.landmarks[INDEX_TIP]
        ix, iy = int(index.x * w), int(index.y * h)

        color = (0, 255, 0) if not self.is_pinching else (255, 0, 0)
        cv2.circle(frame, (ix, iy), 15, color, 2)
        cv2.putText(
            frame,
            "Cursor",
            (ix + 20, iy - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
        )

    def _draw_click_state(self, frame: np.ndarray) -> None:
        if self.is_pinching:
            cv2.putText(
                frame,
                "CLICK",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2,
            )

    def _draw_drag_indicator(self, frame: np.ndarray) -> None:
        if self.is_dragging:
            cv2.putText(
                frame,
                "DRAGGING",
                (50, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )
