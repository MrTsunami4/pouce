from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from pouce.config import Config
from pouce.gestures import FINGER_TIPS, Landmark, get_finger_states, get_first_hand
from pouce.modes.base import BaseMode

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision import HandLandmarkerResult


class RockPaperScissorsMode(BaseMode):
    ROCK = "Rock"
    PAPER = "Paper"
    SCISSORS = "Scissors"
    UNKNOWN = "Unknown"

    label = "Rock Paper Scissors"
    description = (
        "Play Rock Paper Scissors against the CPU! "
        "Countdown starts when hand is detected."
    )

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.landmarks: Sequence[Landmark] | None = None
        self.finger_states: list[bool] = []
        self.state = "WAITING"
        self.timer_start: float = 0.0
        self.player_move = self.UNKNOWN
        self.cpu_move = self.UNKNOWN
        self.result_text = ""
        self.scores = {"Player": 0, "CPU": 0}

    @property
    def num_hands(self) -> int:
        return 1

    @property
    def window_name(self) -> str:
        return "Rock Paper Scissors"

    @property
    def intro_message(self) -> str:
        return "Rock Paper Scissors! Show 0, 2, or 5 fingers."

    def on_result(
        self, result: HandLandmarkerResult, output_image: Any, timestamp_ms: int
    ) -> None:
        hand = get_first_hand(result)
        if hand:
            self.landmarks = hand
            self.finger_states = get_finger_states(hand, self.config)
        else:
            self.landmarks = None
            self.finger_states = []

    def process(self, frame: np.ndarray) -> None:
        current_time = time.time()

        if self.state == "WAITING":
            if self.landmarks:
                self.state = "COUNTDOWN"
                self.timer_start = current_time

        elif self.state == "COUNTDOWN":
            elapsed = current_time - self.timer_start
            if elapsed >= self.config.rps_countdown_seconds:
                self._play_round()
                self.state = "SHOW_RESULT"
                self.timer_start = current_time

        elif self.state == "SHOW_RESULT":
            elapsed = current_time - self.timer_start
            if elapsed >= self.config.rps_result_seconds:
                self.state = "WAITING"
                self.player_move = self.UNKNOWN
                self.cpu_move = self.UNKNOWN
                self.result_text = ""

    def _play_round(self) -> None:
        self.cpu_move = random.choice((self.ROCK, self.PAPER, self.SCISSORS))

        if not self.finger_states:
            self.player_move = self.UNKNOWN
            self.result_text = "No hand detected!"
            return

        count = sum(self.finger_states)

        if count in (0, 1):
            self.player_move = self.ROCK
        elif count in (2, 3):
            if self.finger_states[1] and self.finger_states[2]:
                self.player_move = self.SCISSORS
            else:
                self.player_move = self.UNKNOWN
        elif count == 5:
            self.player_move = self.PAPER
        else:
            self.player_move = self.UNKNOWN

        if self.player_move == self.UNKNOWN:
            self.result_text = "Invalid Move!"
            return

        beats = {
            self.ROCK: self.SCISSORS,
            self.PAPER: self.ROCK,
            self.SCISSORS: self.PAPER,
        }

        if self.player_move == self.cpu_move:
            self.result_text = "Draw!"
        elif beats[self.player_move] == self.cpu_move:
            self.result_text = "You Win!"
            self.scores["Player"] += 1
        else:
            self.result_text = "CPU Wins!"
            self.scores["CPU"] += 1

    def draw(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2

        self._draw_debug(frame)

        cv2.putText(
            frame,
            f"Player: {self.scores['Player']}  CPU: {self.scores['CPU']}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )

        if self.state == "WAITING":
            cv2.putText(
                frame,
                "Show hand to start",
                (center_x - 150, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (200, 200, 200),
                2,
            )

        elif self.state == "COUNTDOWN":
            elapsed = time.time() - self.timer_start
            count = max(0, math.ceil(self.config.rps_countdown_seconds - elapsed))
            text = "GO!" if count <= 0 else str(count)
            color = (0, 255, 0) if count <= 0 else (0, 255, 255)
            x_offset = -60 if count <= 0 else -20
            cv2.putText(
                frame,
                text,
                (center_x + x_offset, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                4,
                color,
                5,
            )

        elif self.state == "SHOW_RESULT":
            cv2.putText(
                frame,
                f"You: {self.player_move}",
                (50, h - 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                f"CPU: {self.cpu_move}",
                (w - 300, h - 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )

            color = (255, 255, 255)
            if "CPU Wins" in self.result_text:
                color = (0, 0, 255)
            elif "Win" in self.result_text:
                color = (0, 255, 0)

            text_size = cv2.getTextSize(
                self.result_text, cv2.FONT_HERSHEY_SIMPLEX, 2, 3
            )[0]
            text_x = (w - text_size[0]) // 2
            cv2.putText(
                frame,
                self.result_text,
                (text_x, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                2,
                color,
                3,
            )

    def _draw_debug(self, frame: np.ndarray) -> None:
        if not self.landmarks:
            return

        h, w = frame.shape[:2]
        count = sum(self.finger_states)
        cv2.putText(
            frame,
            f"Fingers: {count}",
            (20, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        for idx, extended in enumerate(self.finger_states):
            lm_idx = FINGER_TIPS[idx]
            lm = self.landmarks[lm_idx]
            x, y = int(lm.x * w), int(lm.y * h)
            color = (0, 255, 0) if extended else (0, 0, 255)
            cv2.circle(frame, (x, y), 8, color, -1)
            cv2.circle(frame, (x, y), 10, (255, 255, 255), 1)
